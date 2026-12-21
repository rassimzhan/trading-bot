FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bot ./bot
COPY config.example.yaml ./config.example.yaml

# Состояние (открытая позиция, баланс) и свечи живут в томе /app/data,
# поэтому перезапуск контейнера ничего не теряет.
VOLUME ["/app/data"]

CMD ["python", "-m", "bot", "--config", "config.yaml", "paper", "--mode", "sim"]
