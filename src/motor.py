import json
import os
import time
from enum import Enum
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError


# 1. CONTRATO DE DATOS
class Categoria(str, Enum):
    estado_pedido = "estado_pedido"
    cambio = "cambio"
    devolucion = "devolucion"
    otra = "otra"


class Entrada(BaseModel):
    consulta: str = Field(min_length=5, max_length=1000, description="Consulta del usuario")
    id_pedido: str | None = Field(default=None, pattern=r"^A-\d{4}$", description="ID del pedido")


class Salida(BaseModel):
    categoria: Categoria
    respuesta_sugerida: str = Field(min_length=10, max_length=500, description="Respuesta sugerida para la consulta del usuario")
    requiere_humano: bool
    confianza: float = Field(ge=0, le=1)


# 2. CONFIGURACIÓN Y PROMPT COMO PLANTILLA SEPARADA
load_dotenv()  # lee el archivo .env y carga sus valores como variables de entorno

RUTA_PROMPT = Path(__file__).parent / "prompts" / "clasificar_consulta.txt"
SYSTEM_PROMPT = RUTA_PROMPT.read_text(encoding="utf-8")

MODELO = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
UMBRAL_CONFIANZA = 0.5


# 3. LLAMADA AL MODELO
cliente = anthropic.Anthropic()  # toma ANTHROPIC_API_KEY de las variables de entorno


def llamar_modelo(mensajes: list[dict]) -> tuple[str, dict]:
    """Llama a Claude y devuelve el texto de la respuesta y los datos de uso."""
    inicio = time.perf_counter()
    respuesta = cliente.messages.create(
        model=MODELO,
        max_tokens=600,
        system=SYSTEM_PROMPT,
        thinking={"type": "disabled"},
        messages=mensajes,
    )
    latencia_ms = (time.perf_counter() - inicio) * 1000

    texto = "".join(bloque.text for bloque in respuesta.content if bloque.type == "text")
    uso = {
        "tokens_entrada": respuesta.usage.input_tokens,
        "tokens_salida": respuesta.usage.output_tokens,
        "latencia_ms": round(latencia_ms, 1),
    }
    return texto, uso


# 4. MEDICIÓN: costo con los precios publicados del modelo (USD por millón de tokens)
PRECIO_ENTRADA = float(os.getenv("PRECIO_INPUT_USD_POR_MTOK", "0"))
PRECIO_SALIDA = float(os.getenv("PRECIO_OUTPUT_USD_POR_MTOK", "0"))


def calcular_costo(tokens_entrada: int, tokens_salida: int) -> float:
    """Costo en USD de una llamada, según los precios cargados en el .env."""
    return (tokens_entrada * PRECIO_ENTRADA + tokens_salida * PRECIO_SALIDA) / 1_000_000


# 5. MOTOR CON MANEJO DE ERRORES
def errores_legibles(e: ValidationError) -> list[dict]:
    """Convierte los errores de Pydantic en una lista simple: campo, problema y tipo."""
    return [
        {
            "campo": ".".join(map(str, err["loc"])) or "(json completo)",
            "problema": err["msg"],
            "tipo": err["type"],
        }
        for err in e.errors()
    ]


def error_api(codigo: str, e: Exception) -> dict:
    """Error estructurado para fallas de la API: código propio y detalle recortado."""
    return {"ok": False, "error": {"codigo": codigo, "detalle": str(e)[:300]}, "derivar_a_humano": True}


def motor(consulta: str, id_pedido: str | None = None) -> dict:
    """Procesa una consulta y devuelve un resultado estructurado, válido o con error."""
    # 5.1 Validar la entrada antes de gastar tokens
    try:
        entrada = Entrada(consulta=consulta, id_pedido=id_pedido)
    except ValidationError as e:
        return {"ok": False, "error": {"codigo": "ENTRADA_INVALIDA", "errores": errores_legibles(e)},
                "derivar_a_humano": False}

    # 5.2 Llamar al modelo y validar la salida, con un reintento
    mensajes = [{"role": "user", "content": entrada.model_dump_json()}]
    ultimos_errores: list[dict] = []
    total_entrada = total_salida = 0
    latencia_total = 0.0

    def metricas(intentos: int) -> dict:
        """Suma de todos los intentos: tokens, costo, latencia y cantidad de intentos."""
        return {
            "tokens_entrada": total_entrada,
            "tokens_salida": total_salida,
            "costo_usd": round(calcular_costo(total_entrada, total_salida), 6),
            "latencia_ms": round(latencia_total, 1),
            "intentos": intentos,
        }

    for intento in (1, 2):
        try:
            texto, uso = llamar_modelo(mensajes)
        except anthropic.RateLimitError as e:
            return error_api("LIMITE_DE_USO", e)
        except anthropic.APIConnectionError as e:
            return error_api("SIN_CONEXION", e)
        except anthropic.APIStatusError as e:
            return error_api(f"HTTP_{e.status_code}", e)

        total_entrada += uso["tokens_entrada"]
        total_salida += uso["tokens_salida"]
        latencia_total += uso["latencia_ms"]

        try:
            salida = Salida.model_validate_json(texto)
        except ValidationError as e:
            ultimos_errores = errores_legibles(e)
            print(f"[intento {intento}] salida inválida: {ultimos_errores}")
            # Autocorrección: le devolvemos al modelo su respuesta y los errores encontrados
            mensajes.append({"role": "assistant", "content": texto or "(respuesta vacía)"})
            mensajes.append({"role": "user", "content": (
                "Tu respuesta no cumple el formato pedido. Errores: "
                + json.dumps(ultimos_errores, ensure_ascii=False)
                + ". Respondé de nuevo SOLO con el JSON corregido."
            )})
            continue

        # 5.4 Decisión de derivación: el modelo lo pide, confianza baja o devolución
        derivar = (
            salida.requiere_humano
            or salida.confianza < UMBRAL_CONFIANZA
            or salida.categoria == Categoria.devolucion
        )
        return {"ok": True, "salida": salida.model_dump(mode="json"),
                "derivar_a_humano": derivar, "metricas": metricas(intento)}

    # 5.3 Si fallaron los dos intentos: error estructurado, sin cortar el programa
    return {"ok": False, "error": {"codigo": "SALIDA_INVALIDA", "errores": ultimos_errores},
            "derivar_a_humano": True, "metricas": metricas(2)}


if __name__ == "__main__":
    # Caso normal
    print(motor("Quiero devolver mi pedido porque llegó roto", "A-1043"))

    # Caso ambiguo: debería tener confianza baja y derivarse
    print(motor("eh, lo que llegó mal no sé si es el de la caja, o el otro, no entiendo"))

    # Caso forzado: un prompt que pide texto libre hace fallar la validación
    SYSTEM_PROMPT = "Respondé en texto libre, en una sola frase, sin JSON."
    print(motor("Quiero cambiar el talle", "A-1043"))

    # Caso error de API: clave inválida
    cliente = anthropic.Anthropic(api_key="clave-invalida-de-prueba")
    print(motor("Quiero cambiar el talle", "A-1043"))

    # Caso sin conexión: un servidor que no existe, sin reintentos del SDK
    cliente = anthropic.Anthropic(base_url="http://localhost:9", max_retries=0)
    print(motor("Quiero cambiar el talle", "A-1043"))