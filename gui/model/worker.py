"""
worker.py 
Runs one job at a time in a background thread so the window stays responsive
"""
import queue
import threading

class Worker:
    """One background job at a time"""
    def __init__(self):
        self.results=queue.Queue()
        self.samples=queue.Queue()
        self.busy=False
        self._stop=False