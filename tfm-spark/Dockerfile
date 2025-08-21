# Usa Debian 12 (bookworm) para que exista openjdk-17-jdk
FROM python:3.10-slim-bookworm

# Java 17 + deps del sistema
RUN apt-get update && apt-get install -y \
    openjdk-17-jdk \
    build-essential \
    git \
    curl \
    wget \
    ca-certificates \
    libglib2.0-0 \
    libgl1 \
    procps \
    && rm -rf /var/lib/apt/lists/*

# JAVA_HOME para OpenJDK 17 en Debian/amd64
ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH=$JAVA_HOME/bin:$PATH

# Dependencias Python
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Usuario no root y carpeta de trabajo
RUN useradd -ms /bin/bash appuser
USER appuser
WORKDIR /work

CMD ["/bin/bash"]
