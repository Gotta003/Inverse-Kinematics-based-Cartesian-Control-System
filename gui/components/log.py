"""
log.py
LogPanel: scrolled text where every line has a level (info, ok, bad) shown with its color
"""
from tkinter.scrolledtext import ScrolledText

class LogPanel(ScrolledText):
    """Read-only coloured log"""
    STYLES={
        "ok": {"foreground": "#1a7f37"},
        "bad": {"foreground": "#c62828"},
        "head": {"font": ("TkFixedFont", 9, "bold")},
        "info": {}
    }
    
    def __init__(self, master, height=10, **kw):
        super().__init__(master, height=height, font=("TkFixedFont", 9), **kw)
        for tag, style in self.STYLES.items():
            self.tag_config(tag, **style)
        self.configure(state="disabled")
        
    def say(self, text, level="info"):
        """Append line"""
        self.configure(state="normal")
        self.insert("end", text+"\n", level)
        self.configure(state="disabled")
        self.see("end")
        
    def text(self):
        """Whole content"""
        return self.get("1.0", "end")