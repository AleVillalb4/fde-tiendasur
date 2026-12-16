from enum import Enum
from pydantic import BaseModel, Field, ValidationError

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

'''if __name__ == "__main__":
    print(Entrada(consulta="Quiero devolver mi pedido", id_pedido="A-1043"))
    print(Entrada(consulta="¿Cuál es la capital de Francia?"))'''

for datos in [{"consulta": "hola"},
                  {"consulta": "Quiero cambiar el talle", "id_pedido": "A-12"}]:
        try:
            Entrada(**datos)
        except ValidationError as e:
            for err in e.errors():
                print(f"[{err['loc'][0]}] {err['type']}: {err['msg']}")