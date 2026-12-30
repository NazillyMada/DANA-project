# Production architecture

This is how I would deploy and scale the system. It is a design, not something I have run: the repository contains the single-machine version. DANA's actual platform is unknown to me, so the design is cloud-neutral, with GCP and AWS compared below.

![Production architecture](architecture.png)

Editable version: [architecture.svg](architecture.svg)

## What changes from the local version

| Part | In this repository | In production | Why |
|---|---|---|---|
| Ingestion | Background task in the API | Queue and separate workers | A large upload must not slow down questions, and failed pages can be retried |
| Files | Local folder | Object storage | Shared by all workers, versioned, backed up |
| Search index | Embedded Qdrant | Qdrant cluster with replicas | Survives a machine failure |
| Reranker | None | Added after hybrid search | Little to gain on 14 pages, but many similar articles compete in a large collection |
| Page-image search | None | Add for documents with tables, forms or drawings | Finds content that OCR and short descriptions miss |
| Models | Ollama on CPU | vLLM on GPUs | Handles many questions at once |
| Quality | Warnings in the output | Doubtful pages go to a person | A wrong number in a law is costly |
| Access | None | Login and per-document permissions, applied inside the search | A user must never receive text they may not see |

## Key decisions

**Adding documents and answering questions scale separately.** Ingestion comes in bursts and can wait. Questions are steady and cannot. They share the stores, but use separate vision model copies, so a bulk upload does not slow down live answers.

**Only the models use GPUs.** OCR, search and the API run on ordinary machines. Batch vision copies scale to zero when the queue is empty. Live copies stay on, because loading a model takes too long to do while a user waits.

**Index versions are switched, not edited.** A new embedding model or chunking rule means building a second index, running the evaluation set on it, then pointing the API to it. The old one stays available for rollback.

**Laws change.** PostgreSQL records which regulation amends or revokes another, and from when. Search can then default to the law in force and warn about revoked articles. The local version does not do this.

**Everything has a fallback.** If the vision model is down, the API returns the matching articles without a written answer. If the reranker is down, the hybrid order is used.

## Rough sizing

OCR took about 2.4 seconds per page on a 4-core laptop. At that speed, 100,000 documents of 15 pages need about 1,000 machine-hours, or roughly 20 hours on 50 such workers. GPU needs depend on traffic and must be load-tested: I have not measured this system on a GPU.

## GCP or AWS?

Jakarta availability, from the official documentation on 30 December 2026:

| Need | GCP Jakarta (`asia-southeast2`) | AWS Jakarta (`ap-southeast-3`) |
|---|---|---|
| GPU machines | [T4 and G4 (RTX PRO 6000)](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones). No L4 (G2). | [G5, G5g, G7e, P5, P5e, P5en, P6-B300](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-regions.html). No G6. |
| Serverless GPU | [Not in Jakarta](https://docs.cloud.google.com/run/docs/configuring/services/gpu); Cloud Run offers it in Singapore | Not on [SageMaker Serverless](https://docs.aws.amazon.com/sagemaker/latest/dg/serverless-endpoints.html) or [Fargate for ECS](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-tasks-services.html), in any region |
| Kubernetes | Likely, but I did not find it stated directly: [Backup for GKE](https://cloud.google.com/kubernetes-engine/docs/add-on/backup-for-gke/concepts/about-locations) lists Jakarta | [EKS](https://docs.aws.amazon.com/general/latest/gr/eks.html) |

How the parts map to each provider. Apart from the table above, I confirmed only [Cloud SQL](https://docs.cloud.google.com/sql/docs/postgres/locations) and [Memorystore](https://docs.cloud.google.com/memorystore/docs/redis/regions) for Jakarta, so check the others before committing:

| Part | GCP | AWS |
|---|---|---|
| Object storage | Cloud Storage | S3 |
| Queue | Pub/Sub | SQS |
| API and workers | GKE | EKS |
| Scale workers on queue length | KEDA | KEDA |
| Vector search | Qdrant on GKE | Qdrant on EKS |
| PostgreSQL | Cloud SQL | RDS |
| Cache | Memorystore | ElastiCache |
| Gateway and firewall | Load Balancing + Cloud Armor | ALB + WAF |
| Secrets and keys | Secret Manager, Cloud KMS | Secrets Manager, KMS |
| Monitoring | Cloud Monitoring | CloudWatch |

**Recommendation:**

- **AWS, if the GPUs must be in Jakarta.** G5 (NVIDIA A10G, 24 GB) is a sensible size for a vision model of 4 to 8 billion parameters. In GCP's Jakarta region the choice is an older T4 or a much larger RTX PRO 6000.
- **GCP, if running models in Singapore is acceptable** or DANA already uses it. Cloud Run GPUs there scale to zero, which suits ingestion.
- **An existing platform outweighs both.** Team experience and current contracts matter more than these differences, and because everything runs in containers with open models, moving stays possible.

The regulations are public, but users' questions may contain personal or confidential information. Whether questions may leave Indonesia is a decision for DANA's legal and compliance teams, and should be settled before choosing a region. I have not compared prices.
