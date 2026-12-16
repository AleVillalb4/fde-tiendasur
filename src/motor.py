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


if __name__ == "__main__":
    entrada = Entrada(consulta="Quiero devolver mi pedido porque llegó roto", id_pedido="A-1043")
    mensajes = [{"role": "user", "content": entrada.model_dump_json()}]

    texto, uso = llamar_modelo(mensajes)
    print("Texto crudo:", texto)
    print("Uso:", uso)

    costo = calcular_costo(uso["tokens_entrada"], uso["tokens_salida"])
    print(f"Costo USD: {costo:.6f}")

    salida = Salida.model_validate_json(texto)
    print("Validada:", salida.model_dump(mode="json"))