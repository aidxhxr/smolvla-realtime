PY ?= python
CKPT ?= outputs/main/final
EPISODE ?= 14

.PHONY: install test lint bench quality rtc-check replay dryrun report plot all

install:
	$(PY) -m pip install -e ".[lerobot,plots,dev]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

bench:        # ~25 min on a 5090, most of it torch.compile autotuning
	$(PY) -m smolvla_rt.bench --checkpoint $(CKPT) --lerobot-compile

quality:      # every held-out frame through lerobot and the engine at 10/5/3/2/1 steps
	$(PY) -m smolvla_rt.quality --checkpoint $(CKPT)

rtc-check:
	$(PY) scripts/check_rtc.py --checkpoint $(CKPT)

replay:
	$(PY) -m smolvla_rt.replay --checkpoint $(CKPT)

dryrun:
	$(PY) -m smolvla_rt.deploy --checkpoint $(CKPT) --dry-run-episode $(EPISODE)

report:
	$(PY) -m smolvla_rt.report

plot:
	$(PY) -m smolvla_rt.plots

all: bench quality rtc-check replay dryrun plot report
