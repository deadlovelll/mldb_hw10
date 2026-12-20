FROM apache/spark:3.5.6-python3
USER root
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/opt/spark/python:/opt/spark/python/lib/py4j-0.10.9.7-src.zip \
    PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir uv==0.14.0 && uv venv --python 3.12 /opt/venv
COPY requirements.txt /tmp/
RUN uv pip install --no-cache -r /tmp/requirements.txt
USER spark
WORKDIR /app
CMD ["python", "train.py"]
