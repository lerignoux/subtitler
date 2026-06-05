FROM lerignoux/base-ai-service

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg

RUN mkdir -p /app/api/output
WORKDIR /app/api
COPY . /app/api

RUN uv pip install -r /app/api/requirements.txt

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]
