.PHONY: proto install test clean run-server run-client

proto:
	python -m grpc_tools.protoc -I./proto --python_out=. --grpc_python_out=. proto/inference.proto
	@echo "Protobuf files generated"

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/ -v

clean:
	find . -type d -name __pycache__ -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*_pb2.py" -delete
	find . -type f -name "*_pb2_grpc.py" -delete

run-server:
	python main.py --mode server --port 50051

run-client:
	python main.py --mode client --text "Hello world" --task-type paraphrase

.DEFAULT_GOAL: install

