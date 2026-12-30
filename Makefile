.PHONY: test lint serve demo verify-cuda

PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -v

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m vram_calc serve --port 8765

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m vram_calc check --model llama-3.1-8b --precision int4 --mode qlora --batch-size 4 --seq-len 2048 --grad-checkpoint
	@echo ""
	PYTHONPATH=$(PYTHONPATH) python3 -m vram_calc matrix --model qwen-2.5-7b --seq-len 4096

verify-cuda:
	PYTHONPATH=$(PYTHONPATH) python3 benchmarks/verify_cuda_memory.py

lint:
	PYTHONPATH=$(PYTHONPATH) python3 -m compileall -q src tests benchmarks
