"""Display the bundled HTML manual inside the desktop application."""

from pathlib import Path
from urllib.parse import urlsplit


def show_manual(parent, section):
    import tkinter as tk
    import webbrowser
    from tkinter import ttk

    from tkinterweb import HtmlFrame

    # Main and analysis windows share the same manual window.
    root = parent._root()
    window = root.children.get("manual")
    if window is None:
        path = Path(__file__).with_name("manual.html")
        # Character references preserve Greek letters and symbols in Tkhtml's parser.
        html = path.read_text(encoding="utf-8").encode("ascii", "xmlcharrefreplace").decode("ascii")
        window = tk.Toplevel(root, name="manual")
        window.title("RD EQD2 Optimizer Manual")
        window.geometry("860x720")
        window.minsize(480, 360)
        try:
            toolbar = ttk.Frame(window, padding=(10, 6))
            toolbar.pack(fill="x")
            frame = HtmlFrame(window, messages_enabled=False)
            frame.pack(fill="both", expand=True)

            def go_to(section):
                if section == "contents":
                    frame.yview_moveto(0)
                else:
                    frame.document.getElementById(section).scrollIntoView()

            def follow_link(url):
                target = urlsplit(url)
                if target.scheme == "https":
                    webbrowser.open(url)
                elif target.scheme == "file" and target.fragment:
                    go_to(target.fragment)

            frame.configure(on_link_click=follow_link)
            frame.load_html(html, base_url=path.as_uri())
            ttk.Button(toolbar, text="Contents", command=lambda: go_to("contents")).pack(side="left")
            ttk.Button(toolbar, text="Close", command=window.destroy).pack(side="right")
            window.bind("<Escape>", lambda _event: window.destroy())
            window.go_to = go_to
        except Exception:
            window.destroy()
            raise

    window.deiconify()
    window.lift()
    window.after_idle(window.go_to, section)
