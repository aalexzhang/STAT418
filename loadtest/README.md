test load times of web app scroll bar changes

test example run: locust -f loadtest/locustfile.py --headless -u 10 -r 10 -t 60s --host https://gannet-api-472381907479.us-central1.run.app --csv baseline

prints to four different baseline csv files