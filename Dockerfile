FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Generate protobuf files
RUN python -m grpc_tools.protoc -I./proto --python_out=. --grpc_python_out=. proto/inference.proto

# Expose gRPC port
EXPOSE 50051

# Run server by default
CMD ["python", "main.py", "--mode", "server", "--port", "50051"]

