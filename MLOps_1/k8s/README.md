# Task 7 — Kubernetes (local)

Requires a trained model before building the image:

```bash
python scripts/download_data.py
python -m src.train
```

## 1. Build the image

From repo root:

```bash
docker build -t heart-disease-api:latest .
```

## 2. Choose a cluster

### Docker Desktop (Mac/Windows)

1. **Settings → Kubernetes → Enable Kubernetes** → Apply.
2. Context: `kubectl config use-context docker-desktop`
3. Image is already on the Docker daemon; `imagePullPolicy: IfNotPresent` in `deployment.yaml` is enough.

### Minikube

```bash
minikube start
eval $(minikube docker-env)   # build inside Minikube's Docker
docker build -t heart-disease-api:latest .
```

Or load an image built on the host:

```bash
docker build -t heart-disease-api:latest .
minikube image load heart-disease-api:latest
```

Set in `deployment.yaml`: `imagePullPolicy: Never` when using `minikube image load`.

## 3. (Optional) Push to Docker Hub

```bash
docker login
export DOCKER_USER=your-dockerhub-username
docker tag heart-disease-api:latest "$DOCKER_USER/heart-disease-api:v1"
docker push "$DOCKER_USER/heart-disease-api:v1"
```

Edit `k8s/deployment.yaml`: set `image: your-dockerhub-username/heart-disease-api:v1` and `imagePullPolicy: Always`.

## 4. Deploy

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
# Optional (needs Ingress controller):
kubectl apply -f k8s/ingress.yaml
```

Wait for ready:

```bash
kubectl get pods -w
kubectl get svc
```

Screenshot: `kubectl get pods,svc`

## 5. Call the API

### NodePort (default Service)

**Docker Desktop:**

```bash
kubectl port-forward svc/heart-disease-api 8080:8080
curl http://localhost:8080/health
```

Or use NodePort **30080** on the node IP (Minikube: `minikube ip`).

**Minikube:**

```bash
minikube service heart-disease-api --url
# or
curl "$(minikube ip):30080/health"
```

### Ingress (optional)

```bash
# Minikube
minikube addons enable ingress

# Docker Desktop: install ingress-nginx (see Kubernetes docs)

echo "$(minikube ip) heart-disease.local" | sudo tee -a /etc/hosts   # Minikube only
curl http://heart-disease.local/health
```

### Sample predict

```bash
curl -s -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"age":57,"sex":1,"cp":2,"trestbps":140,"chol":240,"fbs":0,"restecg":0,"thalach":150,"exang":0,"oldpeak":1.2,"slope":2,"ca":0,"thal":3}}'
```

(Use the URL/port from NodePort or port-forward.)

## 6. Teardown

```bash
kubectl delete -f k8s/
```