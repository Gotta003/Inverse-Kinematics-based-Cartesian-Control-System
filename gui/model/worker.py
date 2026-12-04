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
        
    def submit(self, name, fn, *args, **kwargs):
        """Start fn(*args, **kwargs) in background"""
        if self.busy:
            return False
        self.busy=True
        self._stop=False
        def work():
            """Run job and post outcome"""
            try:
                self.results.put((name, fn(*args, **kwargs), None))
            except Exception as e:
                self.results.put((name, None, e))
        threading.Thread(target=work, daemon=True).start()
        return True
    
    def on_sample(self, k, q):
        """Callback for execs"""
        self.samples.put((k, q))
        
    def stop_requested(self):
        """Callback for execs"""
        return self._stop
    
    def request_stop(self):
        """Ask running motion to stop"""
        self._stop=True
        
    def poll_results(self):
        """Finished jobs since the last call [(name, result, exception)]"""
        out=[]
        while True:
            try:
                out.append(self.results.get_nowait())
            except queue.Empty:
                break
        if out:
            self.busy=False
        return out
    
    def poll_samples(self):
        """Samples executed since the last call"""
        out=[]
        while True:
            try:
                out.append(self.samples.get_nowait())
            except queue.Empty:
                break
        return out