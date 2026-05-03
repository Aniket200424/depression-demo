FROM yaseryacoob/openface:latest

# Put FeatureExtraction on PATH if it isn't already
ENV PATH="/usr/local/bin:${PATH}"

# Install curl, ca-certificates, and build tools
RUN apt-get update && apt-get install -y curl ca-certificates clang build-essential && rm -rf /var/lib/apt/lists/*

# Download standalone Python 3.11 compatible with older glibc
WORKDIR /opt
RUN curl -L -o python.tar.gz https://github.com/indygreg/python-build-standalone/releases/download/20231002/cpython-3.11.6+20231002-x86_64-unknown-linux-gnu-install_only.tar.gz && \
    tar -xzf python.tar.gz && \
    rm python.tar.gz

ENV PATH="/opt/python/bin:${PATH}"

WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 8004
CMD ["python3", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8004"]
