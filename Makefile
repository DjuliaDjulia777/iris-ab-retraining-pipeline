PY ?= python
export PYTHONPATH := .

install:      ; pip install -r requirements.txt
test:         ; $(PY) -m pytest -q tests
data-drift:   ; $(PY) -m src.cli make-data --drift
data-clean:   ; $(PY) -m src.cli make-data
bootstrap:    ; $(PY) -m src.cli bootstrap
drift:        ; $(PY) -m src.cli drift
train:        ; $(PY) -m src.cli train
register:     ; $(PY) -m src.cli register
serve:        ; $(PY) app.py
simulate:     ; $(PY) -m src.simulate_traffic --phases 30:300,50:300
analyze:      ; $(PY) -m src.cli analyze
promote:      ; $(PY) -m src.cli promote
mlflow-ui:    ; mlflow ui --backend-store-uri $$($(PY) -c "from src import config as C; print(C.MLFLOW_TRACKING_URI)") --port 5001
demo:         ; PY=$(PY) bash scripts/run_demo.sh
