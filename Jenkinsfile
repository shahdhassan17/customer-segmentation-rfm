
pipeline {
    agent any

    options {
        timestamps()
    }

    parameters {
        booleanParam(
            name: 'DEPLOY_TO_MINIKUBE',
            defaultValue: false,
            description: 'Also roll the new image out to the Minikube cluster (needs minikube + kubectl on the agent).'
        )
    }

    stages {
        stage('Build CI Image') {
            steps {
                sh '''
                    docker build \
                      -f Dockerfile.ci \
                      -t customer-segmentation-ci:${BUILD_NUMBER} .
                '''
            }
        }

        stage('Code Quality - Ruff') {
            steps {
                sh '''
                    docker run --rm \
                      customer-segmentation-ci:${BUILD_NUMBER} \
                      ruff check .
                '''
            }
        }

        stage('Run Tests') {
            steps {
                sh '''
                    docker run --rm \
                      customer-segmentation-ci:${BUILD_NUMBER} \
                      python -m pytest -q
                '''
            }
        }

        stage('Build Application Image') {
            steps {
                sh '''
                    docker build \
                      -t customer-segmentation-api:${BUILD_NUMBER} .
                '''
            }
        }
        stage('Deploy Application') {
            steps {
                sh '''
                    docker rm -f customer-segmentation-api-cd || true

                    docker run -d \
                      --name customer-segmentation-api-cd \
                      --restart unless-stopped \
                      -p 8002:8000 \
                      customer-segmentation-api:${BUILD_NUMBER}
                '''
            }
        }

        stage('Deploy to Minikube') {
            when {
                expression { params.DEPLOY_TO_MINIKUBE }
            }
            steps {
                sh '''
                    minikube image load customer-segmentation-api:${BUILD_NUMBER}

                    # Namespace first: apply -f on a folder goes alphabetically.
                    kubectl apply -f kubernetes/namespace.yaml
                    kubectl apply -f kubernetes/

                    kubectl -n customer-segmentation set image \
                      deployment/customer-segmentation-api \
                      api=customer-segmentation-api:${BUILD_NUMBER}

                    kubectl -n customer-segmentation rollout status \
                      deployment/customer-segmentation-api --timeout=120s
                '''
            }
        }
    }
}
