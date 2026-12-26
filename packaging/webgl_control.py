"""Show a red WebGL square beside a blue 2D one, to tell a broken page from a machine that can't show WebGL."""

import threading

import webview

PAGE = """<body style="margin:40px;background:#fff"><canvas id=a width=300 height=300></canvas>
<canvas id=b width=300 height=300></canvas><script>
const g = a.getContext('webgl2');
const draw = () => { g.clearColor(1, 0, 0, 1); g.clear(g.COLOR_BUFFER_BIT); requestAnimationFrame(draw); }; draw();
const c = b.getContext('2d'); c.fillStyle = 'blue'; c.fillRect(0, 0, 300, 300);</script>"""

window = webview.create_window("WebGL control", html=PAGE)
threading.Timer(18, window.destroy).start()
webview.start()
