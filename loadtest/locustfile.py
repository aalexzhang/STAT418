"""Load test for the gannet API. See the README notes on egress before raising users."""
import random

from locust import HttpUser, between, task

PERIODS = ["present", "2041-2060", "2081-2100"]


class MapUser(HttpUser):
    """Someone moving the month slider: one map every 1-2 seconds."""
    wait_time = between(1, 2)

    @task
    def predict(self):
        self.client.get(
            "/predict",
            params={"period": random.choice(PERIODS), "month": random.randint(1, 12)},
            headers={"Accept-Encoding": "gzip"},
            name="/predict",
        )