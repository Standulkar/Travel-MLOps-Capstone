
FROM docker:27-cli AS docker-cli

FROM jenkins/jenkins:lts-jdk21

USER root

# Install Python, pip, venv and utilities
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
        curl \
        ca-certificates \
        coreutils && \
    rm -rf /var/lib/apt/lists/*

# Install Docker CLI
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker

# Install kubectl matching the Kubernetes cluster version
ARG KUBECTL_VERSION=v1.36.1

RUN curl -fsSLO https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl && \
    curl -fsSLO https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/amd64/kubectl.sha256 && \
    echo "$(cat kubectl.sha256)  kubectl" | sha256sum --check && \
    install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl && \
    rm kubectl kubectl.sha256

USER jenkins
