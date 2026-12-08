# Contribución y despliegue continuo

Este repositorio usa integración y despliegue continuos (CI/CD) con GitHub Actions.

## Flujo para contribuir

1. Crea una rama (o un fork) a partir de `main`.
2. Haz tus cambios. Si agregas o actualizas dependencias, hazlo con `uv` para
   mantener `uv.lock` sincronizado:
   ```shell
   uv add <paquete>      # o: uv lock  tras editar pyproject.toml
   ```
3. Abre un Pull Request hacia `main`.
4. **CI** (`.github/workflows/ci.yml`) se ejecuta automáticamente en un runner
   de GitHub: instala con `uv sync --frozen`, compila y verifica que el índice
   de color cargue y la aplicación FastAPI arranque.
5. Cuando el PR se fusiona a `main`, **Deploy** (`.github/workflows/deploy.yml`)
   publica la versión en el servidor y valida que el servicio responda. Si la
   verificación de salud falla, el despliegue se marca en rojo y la versión
   anterior sigue en línea.

## Reglas importantes

- La instalación **siempre** es `uv sync --frozen`: respeta `uv.lock`. No uses
  `pip install -r requirements.txt` para producir el entorno de ejecución, pues
  puede resolver versiones distintas a las probadas (p. ej. Starlette) y romper
  el renderizado de plantillas.
- No comprometas secretos. El servicio no requiere llaves en el repositorio.
- Python 3.13 (ver `pyproject.toml`).

## Prueba local rápida

```shell
uv sync --frozen
uv run python start_webapp.py --host 127.0.0.1 --port 8088
# http://127.0.0.1:8088
```
