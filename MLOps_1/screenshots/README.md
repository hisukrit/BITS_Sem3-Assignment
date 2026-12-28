# Screenshots for the report (Task 8)

Capture after running `docker compose -f docker-compose.monitoring.yml up --build`:

1. **API logs** — terminal or `docker compose logs api` showing `heart_api.access` and `predict` lines.
2. **Prometheus** — http://localhost:9090/targets with `heart-disease-api` **UP**.
3. **Grafana** — http://localhost:3000 (admin / admin) → dashboard **Heart Disease API** with non-empty panels after several `/predict` calls.

Generate sample traffic:

```bash
for i in $(seq 1 20); do
  curl -s -o /dev/null -X POST http://localhost:8080/predict \
    -H "Content-Type: application/json" \
    -d '{"features":{"age":57,"sex":1,"cp":2,"trestbps":140,"chol":240,"fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.2,"slope":2,"ca":0,"thal":3}}'
done
```