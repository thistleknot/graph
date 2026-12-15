
open-webui


	open-webui pipelines
		pipe function, that is the entry point for the pipeline class

		***https://zohaib.me/extending-openwebui-using-pipelines/
		
		#need this to avoid pipeline running twice
			The Issue: OpenWebUI Filter System
			Your pipeline is being called by both the inlet and outlet filters:

			/arxiv_rag_manifold/filter/inlet - processes the request going in
			/arxiv_rag_manifold/filter/outlet - processes the response going out

			Both filters are triggering your pipe() method, causing it to run twice.
			The Solution:
			In OpenWebUI pipelines, you need to specify which filter type your pipeline should handle. Add this to your Pipeline class:

		class Pipeline:
			class Valves(BaseModel):
				# List target pipeline ids (models) that this filter will be connected to.
				# If you want to connect this filter to all pipelines, you can set pipelines to ["*"]
				pipelines: List[str] = []

				# Assign a priority level to the filter pipeline.
				# The priority level determines the order in which the filter pipelines are executed.
				# The lower the number, the higher the priority.
				priority: int = 0

				# Add your custom parameters/configuration here e.g. API_KEY that you want user to configure etc.

		   
			def __init__(self):
				
				self.name = "Arxiv Rag Manifold"
				self.valves = self.Valves()
				print("Initializing Pipeline...")
				self.nlp = None


	open webui response

		curl -X 'POST' \
		  'http://192.168.3.18:8080/api/v1/tasks/queries/completions' \
		  -H 'accept: application/json' \
		  -H 'Content-Type: application/json' \
		  -d '{}'
			  
				
	Base64
		https://github.com/open-webui/pipelines/blob/main/examples/pipelines/providers/google_manifold_pipeline.py
		
		https://docs.openwebui.com/getting-started/quick-start/

		Docker
			docker pull ghcr.io/open-webui/open-webui:main
			docker run -d -p 3000:8080 -v open-webui:/app/backend/data --name open-webui ghcr.io/open-webui/open-webui:main




			docker run -e VECTOR_DB=pgvector -e PGVECTOR_DB_URL=postgresql://langchain:langchain@192.168.3.18:6024/langchain -d -p 3000:8080 -v open-webui:/data/openwebui --name open-webui ghcr.io/open-webui/open-webui:main
			
			docker pull pgvector/pgvector:pg17
			docker run -d --name pgvector-db -p 7024:5432 -e POSTGRES_PASSWORD=mysecretpassword pgvector/pgvector:pg17

	docker pull pgvector/pgvector:pg17

	docker run -d --name pgvector_db \
	  -e POSTGRES_USER=your_username \
	  -e POSTGRES_PASSWORD=your_password \
	  -e POSTGRES_DB=your_database \
	  -p 7024:5432 \
	  pgvector/pgvector:pg17

		nano /root/miniconda3/envs/open-webui/lib/python3.11/.env
				
		VECTOR_DB=pgvector
		PGVECTOR_DB_URL=postgresql://your_username:your_password@127.0.0.1:7024/your_database

		conda activate open-webui
		
		/data/mcpo-venv/bin/python /data/mcpo-venv/bin/mcpo --port 8000 --api-key blahblahblah -- npx -y @modelcontextprotocol/server-memory
		
		pip install -U open-webui serve;
		
		docker start dc11347bd888
		
		VECTOR_DB=pgvector PGVECTOR_DB_URL="postgresql+psycopg://langchain:langchain@192.168.3.18:6024/langchain" open-webui serve

		/etc/systemd/system/:
			# mcpo.service
				# mcpo.service
				[Unit]
				Description=mcpo MCP gateway
				After=network-online.target
				Wants=network-online.target

				[Service]
				Type=simple
				ExecStart=/data/mcpo-venv/bin/mcpo --port 8000 --api-key blahblahblah -- npx -y @modelcontextprotocol/server-memory
				Restart=on-failure
				RestartSec=5
				StandardOutput=journal
				StandardError=journal

				[Install]
				WantedBy=multi-user.target

			# open-webui.service
				# open-webui.service
				[Unit]
				Description=open-webui
				After=network-online.target mcpo.service
				Wants=network-online.target

				[Service]
				Type=simple
				Environment="VECTOR_DB=pgvector"
				Environment="PGVECTOR_DB_URL=postgresql+psycopg://langchain:langchain@192.168.3.18:6024/langchain"
				ExecStart=/opt/conda/envs/open-webui/bin/open-webui serve
				Restart=on-failure
				RestartSec=5

				[Install]
				WantedBy=multi-user.target

			open-webui serve
			
		Emv vars
			https://docs.openwebui.com/getting-started/env-configuration/
			
			nano /root/miniconda3/envs/open-webui/lib/python3.11/.env
		
		env vars
		
		VECTOR_DB
			pgvector
		
		PGVector
		
		PGVECTOR_DB_URL
			Type: str
			Default: The value of the DATABASE_URL environment variable
			Description: Sets the database URL for model storage.
			
		SmolDocling
			
			python pdf_processor.py your_document.pdf --vlm llama_cpp --model-path ./SmolDocling-256M-preview.Q6_K.gguf --enrich-pictures
				
				Requires:
				
					pip install llama-cpp-python
					
					errors
						conda install -c conda-forge libgomp
						
							conda install -c conda-forge gcc
			
			export MISTRAL_API_KEY=<REDACTED>; python parse_file6.py 1301_3781.pdf --enrich-formula --enrich-code --vlm mistral --enrich-pictures --embedded
			
			conda install -c conda-forge cmake ninja
			
			CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=50;52;61;70 -DLLAMA_OPENMP=ON" pip install llama-cpp-python
			
	VECTOR_DB=pgvector
	PGVECTOR_DB_URL="postgresql+psycopg://langchain:langchain@192.168.3.18:6024/langchain"
	open-webui serve
			
			ollama pull nomic-embed-text
					
			# Use the generic RPM repository instead of the distribution-specific one
			curl -s -L https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo | \
			  sudo tee /etc/yum.repos.d/nvidia-container-toolkit.repo
		
			# Update package listings
			sudo dnf update -y

			# Install the NVIDIA Container Toolkit
			sudo dnf install -y nvidia-container-toolkit
		
			# Configure the Docker daemon to recognize the NVIDIA Container Runtime
			sudo nvidia-ctk runtime configure --runtime=docker

			# Restart Docker to apply changes
			sudo systemctl restart docker
			
			docker run --gpus all -p 5001:5001 -it docling-cuda:latest
			
			docker run --gpus all -p 5001:5001 -d docling-cuda:latest
					
			# Run the container with GPU support and enter an interactive shell
			
			docker run --gpus all -e DOCLING_ARTIFACTS_PATH=/root/.cache/docling/models -it docling-cuda:latest bash
			
			docker run --gpus all -e DOCLING_ARTIFACTS_PATH=/root/.cache/docling/models -it quay.io/docling-project/docling-serve-cu124
			
			docker run --gpus all -p 5001:5001 quay.io/docling-project/docling-serve

			# Once inside the container, navigate to the root directory and run the script
			cd /root/
			python minimal.py
		
		pip install "docling-serve[ui]"
		docling-serve run --enable-ui
		
		PGVECTOR_INITIALIZE_MAX_VECTOR_LENGTH
			Type: str
			Default: 1536
			Description: Specifies the maximum vector length for PGVector initialization.
			
		embeddings
		
			ollama
			

	open-webui

		upload images
			https://github.com/open-webui/open-webui/discussions/13154

		docker run -d -p 9099:9099 --add-host=host.docker.internal:host-gateway -v pipelines:/app/pipelines --name pipelines --restart always ghcr.io/open-webui/pipelines:main
		
		Return image
			https://github.com/open-webui/pipelines/commit/dbb68000f7ed950676d85e0ed97e2f8447144b4d
			https://github.com/open-webui/pipelines/blob/main/examples/pipelines/providers/google_manifold_pipeline.py


	open-webui open terminal
		https://docs.openwebui.com/features/extensibility/open-terminal/
		https://github.com/open-webui/open-terminal
			
		docker run -d --name open-terminal --restart unless-stopped \
		  -p 0.0.0.0:8001:8000 \
		  -e OPEN_TERMINAL_API_KEY=your-secret-key \
		  -v ~/open-terminal-files:/home/user \
		  ghcr.io/open-webui/open-terminal
		  
		  settings -> integrations


	openwebui
		ollama
		be sure to precede with
		http
		https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-llama-cpp/


	open-webui-functions
		https://github.com/owndev/Open-WebUI-Functions
		
		https://openwebui.com/home?sort=hot
		https://www.reddit.com/r/OpenWebUI/comments/1kvycp5/outdated_functions_are_a_real_drag_new_community/
			https://github.com/capacitor-community
			https://github.com/hassio-addons

			And a few minutes later u/tjrbkjj creates:

			https://github.com/open-webui/functions


	Global filter's / functions in openwebui

		env vars
		 /root/miniconda3/envs/open-webui/lib/python3.11/.env
		/root/miniconda3/envs/open-webui/lib/python3.11/site-packages/open_webui/data/webui.db

		# get default selected model

		openrouter
			body model

			✅ **The `body` parameter already contains the currently selected model**. You don't need to specify it explicitly in your function code.

			---

			## How to Access the Selected Model

			### In Filter Functions (Inlet/Outlet)

			In filter functions, you can access the model information through the body parameter. The model ID is available at `body.get("model")` and additional model metadata can be found in `body.get("metadata", {}).get("model", {})`.

			**Example:**
			```python
			def inlet(self, body: dict, __user__: Optional[dict] = None) -> dict:
				# Get the model ID that the user selected in the UI
				model_id = body.get("model")
				
				# Get additional model metadata if available
				metadata = body.get("metadata", {})
				model_info = metadata.get("model", {})
				
				print(f"User selected model: {model_id}")
				
				# Your function logic here using the selected model
				return body
			```

			### In Action Functions

			Action functions can access model information through the `__model__` parameter, which contains both the model ID and name.

			**Example:**
			```python
			async def action(
				self, 
				body: dict, 
				__model__: Optional[dict] = None,
				__user__: Optional[dict] = None
			):
				# Access the current model
				model_id = __model__["id"]
				model_name = __model__["name"]
				
				print(f"Current model: {model_name} (ID: {model_id})")
				
				# Your action logic here
				return {"content": "Action completed"}
			```

			### In Pipe Functions

			In Pipe functions, the body parameter contains user information and the model selection, though the `__user__` parameter provides additional user context.

			**Example:**
			```python
			def pipe(self, body: dict, __user__: Optional[dict] = None):
				# The model is in the body
				selected_model = body.get("model")
				
				# You can use this to route to different APIs or logic
				if "gpt" in selected_model:
					# Use OpenAI API
					pass
				elif "claude" in selected_model:
					# Use Anthropic API  
					pass
				
				return body
			```

			---

			## Complete Body Structure

			The `body` dict typically contains:
			```python
			{
				"model": "model-id-string",          # The selected model
				"messages": [...],                    # Conversation history
				"stream": True/False,                 # Streaming preference
				"metadata": {
					"chat_id": "...",                # Current chat ID
					"model": {                        # Additional model info
						"name": "Display Name",
						"id": "model-id"
					}
				},
				# ... other parameters
			}
			```

			---

			## Practical Example: Dynamic Model Routing

			Functions can access and use model information for logging, routing, or conditional logic, as seen in context manager implementations that track model usage.

			```python
			class Filter:
				def inlet(self, body: dict, __user__: Optional[dict] = None) -> dict:
					current_model = body.get("model")
					
					# Adjust behavior based on selected model
					if "llama" in current_model.lower():
						# Add specific context for Llama models
						system_msg = {
							"role": "system",
							"content": "You are using a Llama model."
						}
						body.get("messages", []).insert(0, system_msg)
					
					elif "gpt" in current_model.lower():
						# Different context for GPT models
						system_msg = {
							"role": "system", 
							"content": "You are using a GPT model."
						}
						body.get("messages", []).insert(0, system_msg)
					
					return body
			```

			---

			## Key Takeaway

			**You don't need to hardcode model names** in your OpenWebUI functions. The framework automatically passes the user's selected model through:

			1. **`body["model"]`** - The model ID string
			2. **`body["metadata"]["model"]`** - Additional model metadata (when available)
			3. **`__model__`** parameter - In Actions and some contexts

			This allows your functions to be **model-agnostic** and work with whatever the user selects in the UI, making them more flexible and reusable.

		admin settings
		  models
			search for model by name
			filters
			  context clip filter
		
		functions
			hamburger
				global radio dialog
		