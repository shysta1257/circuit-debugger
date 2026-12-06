# Web demo: docker build -t circuit-debugger . && docker run -p 8000:8000 circuit-debugger
# With a trained model: docker run -p 8000:8000 -v $PWD/best.pt:/models/best.pt \
#   -e CIRCUIT_DEBUGGER_MODEL=/models/best.pt circuit-debugger
# (the model needs the yolo extra: docker build --build-arg EXTRAS=web,yolo ...)
FROM python:3.12-slim

ARG EXTRAS=web
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY examples ./examples
RUN pip install ".[${EXTRAS}]" \
    && useradd --create-home app
USER app

EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "120", \
     "circuit_debugger.web.app:create_app(examples='/app/examples')"]
