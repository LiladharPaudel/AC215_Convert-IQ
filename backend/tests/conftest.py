import os

# The API is built once at import of app.main. Pin the existing tests to the rules backend so they
# never depend on TensorFlow or on DVC artifacts being present; CNN tests opt in explicitly.
os.environ["MODEL_BACKEND"] = "rules"
