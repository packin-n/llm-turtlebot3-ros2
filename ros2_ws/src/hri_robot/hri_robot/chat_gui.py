"""Chat window for the HRI robot (Task 2.iii, GUI front end of dialogue_manager).

Contribution: Chen ZiHan - Task 2.iii (bonus GUI).

Run (same options as the terminal chat):
    ros2 run hri_robot dialogue_manager --gui
    scripts/demo.sh --gui --parser qwen_flash --vlm gemma4 --grounder qwen_flash
    python3 -m hri_robot.dialogue_manager --gui --mock      # offline dry run

The window only replaces input()/print(): parsing, dispatch, history and logging
are the same DialogueManager.  Turns run in a worker thread; the Stop button does
what Ctrl+C does in the terminal (cancel Nav2 and stop the motors).
"""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk

EXAMPLES = ['Go to Room 3 and have a look', 'What can you see?', 'Move to the cup',
            'Is there anything on the floor?', 'Find the room with a bed']


class ChatWindow:
    def __init__(self, args, cfgs, build_system, shutdown_system):
        self.args, self.cfgs = args, cfgs
        self._build, self._shutdown = build_system, shutdown_system
        self.dm = self.ctx = None
        self.busy = False
        self.q: queue.Queue = queue.Queue()       # worker threads -> Tk thread

        self.root = tk.Tk()
        self.root.title('EE5112 HRI Robot - Chat')
        self.root.geometry('820x640')
        self.root.minsize(560, 420)
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        font = ('DejaVu Sans', 11)

        panes = ttk.PanedWindow(self.root, orient=tk.VERTICAL)
        panes.pack(fill=tk.BOTH, expand=True, padx=8, pady=(8, 4))
        self.chat = scrolledtext.ScrolledText(panes, wrap=tk.WORD, font=font, state=tk.DISABLED,
                                              padx=8, pady=6, height=18)
        self.chat.tag_configure('user', foreground='#0b5394', font=(font[0], font[1], 'bold'))
        self.chat.tag_configure('robot', foreground='#1e1e1e')
        self.chat.tag_configure('who', foreground='#38761d', font=(font[0], font[1], 'bold'))
        self.chat.tag_configure('meta', foreground='#888888', font=(font[0], 9))
        self.chat.tag_configure('info', foreground='#b45f06', font=(font[0], 10, 'italic'))
        self.logbox = scrolledtext.ScrolledText(panes, wrap=tk.WORD, font=('DejaVu Sans Mono', 9),
                                                state=tk.DISABLED, height=6, foreground='#555555')
        panes.add(self.chat, weight=4)
        panes.add(self.logbox, weight=1)

        chips = ttk.Frame(self.root)
        chips.pack(fill=tk.X, padx=8)
        for ex in EXAMPLES:
            ttk.Button(chips, text=ex, command=lambda e=ex: self.send(e)).pack(side=tk.LEFT, padx=(0, 4), pady=2)

        bar = ttk.Frame(self.root)
        bar.pack(fill=tk.X, padx=8, pady=4)
        self.entry = ttk.Entry(bar, font=font)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)
        self.entry.bind('<Return>', lambda _e: self.send())
        self.send_btn = ttk.Button(bar, text='Send', command=self.send)
        self.send_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.stop_btn = ttk.Button(bar, text='Stop', command=self.stop)
        self.stop_btn.pack(side=tk.LEFT, padx=(6, 0))

        self.status = tk.StringVar(value='Starting ...')
        ttk.Label(self.root, textvariable=self.status, anchor=tk.W, foreground='#555555').pack(
            fill=tk.X, padx=8, pady=(0, 6))

        self._set_busy(True)
        self.entry.focus_set()
        self.root.after(100, self._drain)
        threading.Thread(target=self._startup, daemon=True).start()

    # ---- worker threads: only put messages on the queue -------------------
    def log(self, msg):
        self.q.put(('log', str(msg)))

    def _startup(self):
        try:
            dm, ctx = self._build(self.args, self.cfgs, log=self.log)
            self.q.put(('ready', (dm, ctx)))
        except Exception as e:  # noqa: BLE001 - show it in the window
            self.q.put(('fatal', f'Start-up failed: {type(e).__name__}: {e}'))

    def _turn(self, text):
        try:
            tr = self.dm.handle_turn(text)
            self.q.put(('reply', tr))
        except Exception as e:  # noqa: BLE001
            self.q.put(('info', f'Error: {type(e).__name__}: {e}'))
            self.q.put(('done', None))

    # ---- Tk thread ----------------------------------------------------------
    def _drain(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                if kind == 'log':
                    self._append(self.logbox, data + '\n')
                elif kind == 'ready':
                    self.dm, self.ctx = data
                    self._say('info', 'Robot ready. Type a request, or click an example below.')
                    self._set_busy(False)
                elif kind == 'fatal':
                    self._say('info', data)
                    self.status.set('Not connected')
                elif kind == 'info':
                    self._say('info', data)
                elif kind == 'reply':
                    self._append(self.chat, 'Robot: ', 'who')
                    self._append(self.chat, data.reply + '\n', 'robot')
                    self._append(self.chat, f'{data.total_s:.1f} s, ${data.cost_usd:.4f}\n\n', 'meta')
                    self._set_busy(False)
                elif kind == 'done':
                    self._set_busy(False)
        except queue.Empty:
            pass
        self.root.after(100, self._drain)

    def send(self, text=None):
        if self.busy or self.dm is None:
            return
        text = (text if text is not None else self.entry.get()).strip()
        self.entry.delete(0, tk.END)
        if not text:
            return
        if text.lower() in ('quit', 'exit', 'bye'):
            self.close()
            return
        self._append(self.chat, 'You: ', 'user')
        self._append(self.chat, text + '\n', 'user')
        self._set_busy(True)
        threading.Thread(target=self._turn, args=(text,), daemon=True).start()

    def stop(self):
        if self.dm is None:
            return
        self.dm.cancel.set()
        self.dm.nav.cancel()
        self.dm.robot.stop()
        self._say('info', 'Stop requested - cancelling the current action.')

    def close(self):
        if self.dm is not None:
            self.dm.cancel.set()
            self._shutdown(self.dm, self.ctx)
        self.root.destroy()

    def _set_busy(self, busy):
        self.busy = busy
        self.send_btn.state(['disabled'] if busy else ['!disabled'])
        self.stop_btn.state(['!disabled'] if busy and self.dm else ['disabled'])
        if self.dm is not None:
            st = self.dm.state()
            tot = self.dm.calls.totals()
            self.status.set(f"{'Working ...' if busy else 'Ready'}   |   {st['current_room']}   |   "
                            f"{tot['calls']} model calls, ${tot['cost_usd']:.4f}")

    def _say(self, tag, text):
        self._append(self.chat, text + '\n\n', tag)

    @staticmethod
    def _append(box, text, tag=None):
        box.configure(state=tk.NORMAL)
        box.insert(tk.END, text, tag)
        box.configure(state=tk.DISABLED)
        box.see(tk.END)

    def run(self):
        self.root.mainloop()


def run_gui(args, cfgs, build_system, shutdown_system):
    ChatWindow(args, cfgs, build_system, shutdown_system).run()
