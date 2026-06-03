PROJECT_ROOT := ..

deploy:
	@echo Deploying $(PROJECT_NAME) service...
	@cd $(PROJECT_ROOT) && set "PYTHONPATH=." && python $(MODULE)

deploy_rag: PROJECT_NAME=Rag-Ollama
deploy_rag: MODULE=jobs/core/deploy_ollama_rag_service.py
deploy_rag: deploy