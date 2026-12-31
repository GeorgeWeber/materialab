# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""What the interface does: the recipe being edited, the runs, and what is shown. The layout is in `screen.py`.

Everything on the screen is a function of `server.state`. The methods here are what buttons and forms call; they
can be called without a browser, which is how the tests use them.
"""

import asyncio
import base64
import os
import string
import time
from pathlib import Path

from trame.app import get_server

from . import bridge, charts, checks, files, templates, units, view
from .jobs import Runs, Worker
from .recipe import Recipe, RecipeError, RecipeStep, check_type, readable
from .registry import FIRST, GROUPS, STEPS

EMPTY_SHOWN = dict(texture={"figures": []}, name="", title="", when="", status="", words="", problem="", details="", cautions=[], numbers=[], chart="",
                   legend=[], seconds="", steps=[], changed="")  # fmt: skip
STATUS = {"done": "Finished", "failed": "Failed", "stopped": "Stopped", "crashed": "Ended without a word", "running": "Running"}  # fmt: skip
ELSEWHERE = "Folders on another computer are not opened. Give the folder a drive letter first."
ENDINGS = {"recipe": (".json",), "save": (".json",), "script": (".py",), "vti": (".vti",)}  # fmt: skip
GROUP_WORDS = {
    "Make": "Make a material",
    "Import": "Open a file",
    "Change": "Change the material",
    "Process models": "Process models: from a process to grains",
    "All-in-one laser models": "All-in-one laser models: heat and grains in one, or the heat alone",
    "Property models": "Property models: from grains to stress and strain",
}


class App:
    def __init__(self, folder, server=None, worker=None):
        self.server = server or get_server("shop_floor", client_type="vue3")
        self.state, self.ctrl = self.server.state, self.server.controller
        self.runs, self.worker = Runs(folder), worker or Worker()
        self.scene = view.Scene()
        self.recipe, self.history = Recipe(), []
        self.wrong = {}  # (step id, setting): (what was typed, why it cannot be used)
        self.status = {}  # step id: running, done, kept, failed
        self.machine = checks.Machine()
        self.open_step = ""
        self.running = None  # name of the folder, steps, start
        self.result, self.ran = None, None  # result and recipe of the run on show
        self.compared = None  # (name, result, recipe) of the run next to it
        self._log, self._own_range, self._leaving = [], None, False
        self._last_folder = (
            {}
        )  # True: that of data files, False: that of recipes and scripts
        self._start_state()
        self.refresh()
        self.refresh_runs()

    # ------------------------------------------------------------------------------------- state

    def _start_state(self):
        s = self.state
        s.trame__title, s.address = "Shop Floor", "/"
        s.page, s.can_run, s.machine_text, s.machine_ok = "start", False, "Starting ...", True  # fmt: skip
        s.templates = [dict(key=t.key, title=t.title, text=t.text, gives=t.gives, icon=t.icon, gpu=t.gpu,
                            time=f"about {t.seconds} s" if t.seconds else "needs your file") for t in templates.TEMPLATES]  # fmt: skip
        s.steps, s.problems, s.recipe_name, s.can_undo = [], [], "", False
        s.verdict, s.verdict_tone = "", "good"
        s.show_help = False
        s.active, s.share, s.progress_text, s.elapsed, s.log = False, None, "", "", ""
        s.shown, s.run_list, s.compare, s.compare_title, s.differences = dict(EMPTY_SHOWN), [], "", "", []  # fmt: skip
        s.after, s.fields, s.field, s.parts, s.part, s.field_note, s.block_text = 0, [], "", [], "", "", ""  # fmt: skip
        s.key = {"kind": ""}
        s.cut_x, s.cut_y, s.cut_z = [0, 100], [0, 100], [0, 100]
        s.dialog, s.script, s.copied, s.catalogue = "", "", "", self._catalogue()
        s.browse = dict(purpose="", title="", folder="", entries=[], name="", message="", action="")  # fmt: skip
        s.message, s.big_chart, s.table, s.gone = "", "", [], False
        for name in ("cut_x", "cut_y", "cut_z"):
            s.change(name)(self._cut_changed)

    @staticmethod
    def _catalogue():
        out = []
        steps = sorted(STEPS.items(), key=lambda item: item[0] not in FIRST)
        for group in GROUPS:
            rows = [dict(kind=k, title=s.title, purpose=s.purpose, starts=s.starts, gpu=s.gpu(s.defaults()),
                         needs=", ".join(n.name for n in s.needs(s.defaults())))
                    for k, s in steps if s.group == group]  # fmt: skip
            out.append(dict(name=group, words=GROUP_WORDS[group], rows=rows))
        return out

    def say(self, text):
        """A short message at the bottom of the screen."""
        self.state.message = text

    # ---------------------------------------------------------------------------- the recipe on screen

    def refresh(self):
        """Puts the recipe and its problems on the screen."""
        s, states = self.state, checks.walk(self.recipe)
        found = checks.look(self.recipe, self.machine)
        for (id, name), (typed, why) in self.wrong.items():
            step = self.recipe.find(id)[1].step
            found.insert(0, checks.Problem("error", f"{step.setting(name).label}: {why}.", id, name))  # fmt: skip
        self.found = found
        s.recipe_name, s.can_undo = self.recipe.name, bool(self.history)
        rows = []
        for n, step in enumerate(self.recipe.steps):
            before = states[n - 1] if n else checks.State({})
            rows.append(self._step_row(n, step, before, states[n], [p for p in found if p.step == step.id]))  # fmt: skip
        s.steps = rows
        place = {step.id: n + 1 for n, step in enumerate(self.recipe.steps)}
        s.problems = [dict(level=p.level, text=p.text, step=p.step, where=f"Step {place[p.step]}" if p.step in place else "", index=n,
                           fixes=[f.label for f in p.fixes]) for n, p in enumerate(found)]  # fmt: skip
        s.verdict = checks.summary(found)
        s.verdict_tone = "bad" if self._errors() else "care" if any(p.level == "warning" for p in found) else "good"  # fmt: skip
        self._mark_changed()

    def _errors(self):
        return [p for p in self.found if p.level == "error"]

    def _step_row(self, n, s, before, now, found):
        step = s.step
        worst = "error" if any(p.level == "error" for p in found) else "warning" if any(p.level == "warning" for p in found) else ""  # fmt: skip
        row = dict(id=s.id, number=n + 1, title=step.title, brief=self._brief(s), open=s.id == self.open_step, level=worst, first=n == 0,
                   last=n == len(self.recipe.steps) - 1, starts=step.starts, status=self.status.get(s.id, ""))  # fmt: skip
        if not row["open"]:
            return row
        basic, more = [], {}
        for setting in step.settings:
            if not setting.active(s.settings):
                continue
            line = self._setting_row(s, setting, before, found)
            if setting.advanced:
                more.setdefault(setting.group or "Other", []).append(line)
            else:
                basic.append(line)
        last = None
        for line in basic:
            line["head"], last = line["group"] if line["group"] != last else "", line["group"]  # fmt: skip
        lines = [x for group in more.values() for x in group]
        row.update(
            purpose=step.purpose,
            note=step.note,
            basic=basic,
            more=[dict(name=k, rows=v) for k, v in more.items()],
            more_count=len(lines),
            more_changed=sum(x["changed"] for x in lines),
            more_wrong=any(x["message"] for x in lines),
            problems=[dict(level=p.level, text=p.text, index=self.found.index(p), fixes=[f.label for f in p.fixes]) for p in found if not p.setting],
            makes=_size(now.shape) if step.starts else "Gives: " + ", ".join(f.name for f in step.makes(s.settings)) if step.makes(s.settings) else "",
        )  # fmt: skip
        return row

    @staticmethod
    def _brief(s):
        """The first settings in one line."""
        out = []
        for setting in s.step.settings:
            value = s.settings[setting.name]
            if setting.advanced or not setting.active(s.settings) or setting.kind == "switch" or value in ("", None):  # fmt: skip
                continue
            if setting.kind == "sizes":
                out.append(" × ".join(map(str, value)))
            elif setting.kind == "place":
                out.append(f"{setting.label}: {', '.join(units.text(v) for v in value)}{units.text(0, setting.unit)[1:]}")  # fmt: skip
            elif setting.kind == "choice":
                out.append(next(t for v, t in setting.choices if v == value))
            elif setting.kind == "file":
                out.append(Path(value).name)
            elif setting.kind in ("number", "integer"):
                out.append(units.text(value, setting.unit) if setting.unit else f"{setting.label}: {units.text(value)}")  # fmt: skip
            else:
                out.append(str(value))
            if len(out) == 3:
                break
        return " · ".join(out)

    def _setting_row(self, s, setting, before, found):
        value = s.settings[setting.name]
        typed, why = self.wrong.get((s.id, setting.name), (None, ""))
        messages = [p for p in found if p.setting == setting.name]
        standard = s.step.default(setting)
        out = dict(name=setting.name, label=setting.label, help=self._help(setting), kind=setting.kind, unit=units.shown(setting.unit), group=setting.group,
                   message=" ".join(p.text for p in messages), level=messages[0].level if messages else "", changed=value != standard,
                   fixes=[dict(label=f.label, index=self.found.index(p), n=n) for p in messages for n, f in enumerate(p.fixes)],
                   standard=self._typed(setting, standard), value="", empty="", values=[], choices=[])  # fmt: skip
        if setting.kind in ("sizes", "place"):
            out["values"] = [units.plain(v) for v in value] if typed is None else typed
        elif setting.kind == "switch":
            out["value"] = value
        elif setting.kind in ("choice", "field", "item"):
            options = list(setting.choices)
            if setting.kind == "field":
                options += [(f, f) for f in before.fields]
            if setting.kind == "item":
                options = [("", "(none)")] + [(v, "/".join(v.split("/")[-2:])) for v in s.step.offers(s.settings, setting.name)]  # fmt: skip
            if value not in [v for v, _ in options]:
                options.append((value, f"{value} (missing)" if value else "(none)"))
            out["choices"] = [dict(value=str(n), title=t) for n, (_, t) in enumerate(options)]  # fmt: skip
            out["value"] = str([v for v, _ in options].index(value))
            out["options"] = [v for v, _ in options]
        elif setting.kind in ("text", "name"):
            # what an empty box means is shown in grey, not as text that has to be deleted
            out["value"] = value if typed is None else typed
            out["empty"] = next((t for v, t in setting.choices if v == ""), "")
        else:
            out["value"] = self._typed(setting, value) if typed is None else typed
        return out

    @staticmethod
    def _help(setting):
        words = [setting.help]
        if setting.example:
            words.append("Only an example value.")
        return " ".join(filter(None, words))

    @staticmethod
    def _typed(setting, value):
        if setting.kind in ("number", "integer"):
            return units.plain(value)
        if setting.kind in ("sizes", "place"):
            return ", ".join(units.plain(v) for v in value)
        if setting.kind == "switch":
            return "on" if value else "off"
        return str(next((t for v, t in setting.choices if v == value), value))

    # ----------------------------------------------------------------------------- changing the recipe

    def _remember(self):
        self.history = self.history[-49:] + [(self.recipe.to_dict(), [s.id for s in self.recipe.steps], self.recipe._made)]  # fmt: skip

    def undo(self):
        if not self.history:
            return
        data, ids, made = self.history.pop()
        self.recipe = Recipe.from_dict(data)
        for s, id in zip(self.recipe.steps, ids):
            s.id = id
        self.recipe._made, self.wrong, self.status = made, {}, {}
        self.refresh()

    def _changed(self, position):
        """Results of this step and of those after it no longer belong to the recipe."""
        for s in self.recipe.steps[position:]:
            self.status.pop(s.id, None)
        self.refresh()

    def set_value(self, id, name, value, index=None):
        """From a form. index: which of three numbers, or for a list of choices None and the place as value."""
        position, s = self.recipe.find(id)
        setting = s.step.setting(name)
        if setting.kind in ("choice", "field", "item"):
            row = self._setting_row(s, setting, checks.walk(self.recipe)[position - 1] if position else checks.State({}), [])  # fmt: skip
            value = row["options"][int(value)]
        typed = value
        if index is not None:
            typed = self.wrong[id, name][0] if (id, name) in self.wrong else [units.plain(v) for v in s.settings[name]]  # fmt: skip
            typed = [*typed[:index], str(value), *typed[index + 1 :]]
        self.wrong.pop((id, name), None)
        try:
            new = check_type(setting, typed)
        except ValueError as problem:
            self.wrong[id, name] = typed, str(problem)
            return self.refresh()
        if new == s.settings[name] and type(new) is type(s.settings[name]):
            return self.refresh()
        self._remember()
        s.settings[name] = new
        if s.step.fill is not None:
            for other, value in s.step.fill(s.settings, name).items():
                s.settings[other] = value
        self._changed(position)

    def set_standard(self, id, name):
        position, s = self.recipe.find(id)
        self._remember()
        self.wrong.pop((id, name), None)
        s.settings[name] = s.step.default(s.step.setting(name))
        self._changed(position)

    def set_name(self, name):
        self.recipe.name = readable(" ".join(str(name).split()))[:80] or "Recipe"
        self.state.recipe_name = self.recipe.name

    def toggle_step(self, id):
        self.open_step = "" if self.open_step == id else id
        self.refresh()

    def add_step(self, kind, before=None, settings=None):
        """After the open step, or in front of the step `before`. A step that makes a material replaces the first one."""
        self._remember()
        steps = self.recipe.steps
        if STEPS[kind].starts and before is None:
            if steps and steps[0].step.starts:
                self._forget(steps.pop(0).id)
            position = 0
        elif before is not None:
            position = self.recipe.find(before)[0]
        elif self.open_step:
            position = self.recipe.find(self.open_step)[0] + 1
        else:
            position = len(steps)
        new = self.recipe.add(kind, position, **(settings or {}))
        self.open_step = new.id
        self.state.dialog = ""
        self._changed(position)

    def _forget(self, id):
        self.wrong = {k: v for k, v in self.wrong.items() if k[0] != id}
        self.status.pop(id, None)
        if self.open_step == id:
            self.open_step = ""

    def remove_step(self, id):
        self._remember()
        position, s = self.recipe.find(id)
        self.recipe.steps.remove(s)
        self._forget(id)
        self._changed(position)
        self.say(f"Removed '{s.step.title}'. Undo brings it back.")

    def move_step(self, id, by):
        position, s = self.recipe.find(id)
        new = position + by
        if 0 <= new < len(self.recipe.steps):
            self._remember()
            self.recipe.steps.insert(new, self.recipe.steps.pop(position))
            self._changed(min(position, new))

    def copy_step(self, id):
        self._remember()
        position, s = self.recipe.find(id)
        self.recipe._made += 1
        new = RecipeStep(f"s{self.recipe._made}", s.kind, dict(s.settings))
        self.recipe.steps.insert(position + 1, new)
        self.open_step = new.id
        self._changed(position + 1)

    def apply_fix(self, index, n=0):
        fix = self.found[index].fixes[n]
        if fix.add:
            step = STEPS[fix.add]
            self.add_step(fix.add, None if step.starts else fix.step, dict(fix.change))
        else:
            self._remember()
            position, s = self.recipe.find(fix.step)
            s.settings.update(dict(fix.change))
            self._changed(position)

    def go_to(self, id):
        if id:
            self.open_step = id
            self.refresh()

    # -------------------------------------------------------------------------- beginning and opening

    def _new_recipe(self, recipe, open_step=""):
        self.recipe, self.history, self.wrong, self.status = recipe, [], {}, {}
        self.open_step = open_step
        self.state.page, self.state.dialog = "work", ""
        self.refresh()

    def use_template(self, key):
        recipe = templates.find(key).recipe()
        first = next((s.id for s in recipe.steps if any(x.kind == "file" and x.active(s.settings) for x in s.step.settings)), "")  # fmt: skip
        self._new_recipe(recipe, first or recipe.steps[-1].id)

    def start_empty(self):
        self._new_recipe(Recipe())
        self.state.dialog = "add"

    def show_start(self):
        self.refresh_runs()
        self.state.page = "start"

    def open_recipe(self, path):
        """Returns an explanation if the file cannot be used."""
        try:
            recipe = Recipe.load(path)
        except RecipeError as problem:
            return str(problem)
        self._new_recipe(recipe)
        self.say(f"Opened {Path(path).name}.")
        return ""

    # ------------------------------------------------------------------------------- choosing a file

    def choose_file(self, purpose, id="", setting=""):
        """purpose: recipe, save, script, vti, or file for a setting of a step."""
        self._browse_for = purpose, id, setting
        title = {"recipe": "Open a recipe", "save": "Save the recipe", "script": "Save the script", "vti": "Save for ParaView"}.get(purpose, "Choose a file")  # fmt: skip
        ending = {"save": ".json", "script": ".py", "vti": ".vti"}.get(purpose, "")
        folder = self._last_folder.get(purpose == "file", Path.home())
        if purpose == "file":
            self._endings = tuple(e for e, _ in self.recipe.find(id)[1].step.setting(setting).choices)  # fmt: skip
            chosen = self.recipe.find(id)[1].settings[setting]
            folder = Path(chosen).parent if chosen and Path(chosen).parent.is_dir() else folder  # fmt: skip
        else:
            self._endings = ENDINGS[purpose]
        name = self.state.shown["title"] if purpose == "vti" else self.recipe.name
        name = "".join(c for c in name if c not in '\\/:*?"<>|').strip() + ending if ending else ""  # fmt: skip
        self.state.browse = dict(self.state.browse, purpose=purpose, title=title, name=name, message="", action="Save" if ending else "Open")  # fmt: skip
        # A home folder on another computer is not opened: begin with the drives
        self.browse_to("" if files.is_elsewhere(str(folder)) else str(folder))
        self.state.dialog = "browse"

    def browse_to(self, folder):
        browse, entries = dict(self.state.browse, message=""), []
        path = Path(folder.strip().strip('"'))
        if files.is_elsewhere(str(path)):
            self.state.browse = browse | {"message": ELSEWHERE}
            return
        if folder and path.is_file():  # the whole path of a file, typed or pasted
            if browse["action"] == "Open":
                return self.browse_done(folder)
            browse["name"], path = path.name, path.parent
        try:
            if folder == "":
                entries = [dict(name=d, folder=True, path=d) for d in _drives()]
            else:
                # `resolve` would turn a drive letter for a shared folder into the name of the other computer
                path = Path(os.path.abspath(path))
                for p in sorted(path.iterdir(), key=lambda p: p.name.lower()):
                    if p.name.startswith((".", "$")):
                        continue
                    try:
                        folder_there = p.is_dir()
                    except OSError:
                        continue
                    if folder_there or p.suffix.lower() in self._endings:
                        entries.append(dict(name=p.name, folder=folder_there, path=str(p)))  # fmt: skip
                entries.sort(key=lambda e: not e["folder"])
                self._last_folder[self._browse_for[0] == "file"] = path
        except OSError as problem:
            browse["message"] = f"This folder cannot be opened: {problem.strerror or problem}."  # fmt: skip
            self.state.browse = browse
            return
        up = "" if folder == "" or path.parent == path else str(path.parent)
        browse.update(folder="" if folder == "" else str(path), up=up, top=folder == "", entries=entries[:1000])  # fmt: skip
        self.state.browse = browse

    def browse_pick(self, entry_path, folder):
        if folder:
            self.browse_to(entry_path)
        else:
            self.browse_done(entry_path)

    def browse_done(self, typed, replace=False):
        """Opens or saves. Asks before it writes over a file."""
        purpose, id, setting = self._browse_for
        browse = dict(self.state.browse, message="", ask=False)
        typed = str(typed).strip().strip('"')
        path = Path(typed) if Path(typed).is_absolute() else Path(browse["folder"]) / typed  # fmt: skip
        if not typed:
            browse["message"] = "Enter a name or choose a file."
        elif files.is_elsewhere(typed) or files.is_elsewhere(str(path)):
            browse["message"] = ELSEWHERE
        elif path.is_dir():
            return self.browse_to(str(path))
        elif browse["action"] == "Save":
            if path.suffix.lower() not in self._endings:
                path = path.with_name(path.name + self._endings[0])
            if path.exists() and not replace:
                browse.update(ask=True, name=path.name, message=f"There is already a file {path.name}. Write over it?")  # fmt: skip
            else:
                try:
                    self._save(purpose, path)
                    self.state.dialog = ""
                    self.say(f"Saved {path}.")
                except OSError as problem:
                    browse["message"] = f"The file cannot be written: {problem.strerror or problem}."  # fmt: skip
        elif not path.is_file():
            browse["message"] = f"There is no file {path.name} in this folder."
        elif purpose == "recipe":
            browse["message"] = self.open_recipe(path)
        else:
            self.set_value(id, setting, str(path))
            self.state.dialog = ""
        self.state.browse = browse

    def _save(self, purpose, path):
        if purpose == "save":
            self.recipe.save(path)
        elif purpose == "script":
            path.write_text(self.recipe.script(), encoding="utf-8")
        else:
            row = self.result["steps"][self.state.after]
            view.save_vti(row["material"], self._arrays(self.state.shown["name"]), path)

    def show_script(self):
        if self.wrong or not self.recipe.steps:
            self.say("Put the settings marked in red right first; then there is a script.")  # fmt: skip
            return
        self.state.script, self.state.copied = self.recipe.script(), ""
        self.state.dialog = "script"

    # --------------------------------------------------------------------------------------- running

    def run(self):
        if self.running or not self.recipe.steps:
            return
        self.refresh()
        errors = self._errors()
        if errors:
            self.go_to(errors[0].step)
            self.state.dialog = "problems"
            return
        if not self.worker.ready:
            self.say(
                "The calculating process is still starting. Try again in a moment."
            )
            return
        try:
            folder = self.runs.new(self.recipe)
        except OSError as problem:
            self.say(f"The folder for runs cannot be written: {problem.strerror or problem}.")  # fmt: skip
            return
        self.worker.run(self.recipe, folder)
        self.running = dict(name=folder.name, ids=[s.id for s in self.recipe.steps], titles=[s.step.title for s in self.recipe.steps], start=time.monotonic())  # fmt: skip
        self.status, self._log = {}, []
        s = self.state
        s.active, s.share, s.progress_text, s.elapsed, s.log = True, None, "Starting", "0 s", ""  # fmt: skip
        self.refresh()

    def stop(self):
        if not self.running:
            return
        self.worker.stop()
        self.state.can_run = False
        self._ended("stopped")

    def tick(self):
        """Takes in what the worker has said. Called ten times a second."""
        news = self.worker.poll()
        for message in news:
            kind = message[0]
            if kind == "machine":
                self._machine(message[1])
            elif kind == "ready":
                self.state.can_run = True
            elif kind == "log":
                self._log = (self._log + message[1].split("\n"))[-300:]
                self.state.log = "\n".join(self._log)
            elif kind == "done":
                self._ended(message[1])
            elif self.running:
                self._progress(message)
        if self.running:
            seconds = time.monotonic() - self.running["start"]
            text = _duration(seconds)
            if text != self.state.elapsed:
                self.state.elapsed = text
        return bool(news)

    def _progress(self, message):
        kind, n = message[:2]
        id, count = self.running["ids"][n], len(self.running["ids"])
        if kind == "step":
            self.status[id] = message[2]
            self.state.share = None
            self.state.progress_text = f"Step {n + 1} of {count}: {self.running['titles'][n]}"  # fmt: skip
            self._show_status()
        elif kind == "saved" and self.status.get(id) != "kept":
            self.status[id] = "done"
            self._show_status()
        elif kind == "progress":
            self.state.share = round(100 * message[2])

    def _show_status(self):
        self.state.steps = [dict(r, status=self.status.get(r["id"], "")) for r in self.state.steps]  # fmt: skip

    def _ended(self, status):
        if not self.running:
            return
        name, ids = self.running["name"], self.running["ids"]
        self.running = None
        self.state.active = False
        if status != "done":
            for id in ids:
                if self.status.get(id) == "running":
                    self.status[id] = "failed" if status != "stopped" else ""
        self.refresh()
        self.refresh_runs()
        self.show_run(name)

    def _machine(self, found):
        self.machine = checks.Machine(**found)
        m = self.machine
        self.state.machine_ok = bool(m.gpu)
        if m.gpu:
            name = m.gpu_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
            self.state.machine_text = f"{name}, {m.gpu_free / 2**30:.1f} GB free"
        else:
            self.state.machine_text = "No graphics card"
        self.refresh()

    # --------------------------------------------------------------------------------------- results

    def _arrays(self, name):
        return self.runs.path(name) / "arrays"

    def refresh_runs(self):
        rows = []
        for r in self.runs.list()[:50]:
            when, title = _split_name(r["name"])
            rows.append(dict(name=r["name"], title=title, when=when, status=r["status"], words=STATUS.get(r["status"], r["status"]), seconds=_duration(r["seconds"]), usable=r["steps"] > 0))  # fmt: skip
        self.state.run_list = rows

    def show_run(self, name):
        """Puts a run in the middle and on the right."""
        try:
            result, recipe = self.runs.result(name), self.runs.recipe(name)
        except (OSError, ValueError):
            self.say("This run cannot be read. Its folder may have been moved.")
            return self.refresh_runs()
        self.result, self.ran = result, recipe
        when, title = _split_name(name)
        problem = result.get("problem") or {}
        words = ""
        if problem:
            n = problem.get("step")
            where = f"Step {n + 1}: " if n is not None and result["status"] == "failed" else ""  # fmt: skip
            words = where + problem["text"]
        self.state.shown = dict(
            EMPTY_SHOWN, name=name, title=title, when=when, status=result["status"], words=STATUS[result["status"]], problem=words,
            details=problem.get("details", ""), seconds=_duration(result["seconds"]),
            cautions=[_sentence(w) for s in result["steps"] for w in s["warnings"]],
            steps=[dict(value=n, title=f"{n + 1}. {s['title']}") for n, s in enumerate(result["steps"])],
            texture=_texture_words(result["steps"]),
            numbers=[x | {"text": units.text(x["value"], x["unit"])} for s in result["steps"] for x in s["numbers"]],
        )  # fmt: skip
        if self.compared and self.compared[0] == name:
            self.stop_comparing()
        self._draw_curves()
        self._mark_changed()
        self._own_range = None
        self.state.page = "work"
        if result["steps"]:
            self.show_step(len(result["steps"]) - 1)
            self._open(result["steps"][-1]["kind"])
        else:
            self.scene.clear(0)
            self.state.fields, self.state.key, self.state.block_text = [], {"kind": ""}, ""  # fmt: skip
            self._update_view()

    def _mark_changed(self):
        """Says so if the recipe is no longer that of the picture."""
        if self.ran is None or not self.state.shown["name"]:
            return
        changed = ""
        if self.ran.name != self.recipe.name:
            changed = "This is an earlier run of another recipe. Press Run for the one on the left."  # fmt: skip
        elif self.ran.to_dict()["steps"] != self.recipe.to_dict()["steps"]:
            changed = "The recipe has changed since this run. Press Run to see the effect."  # fmt: skip
        if changed != self.state.shown["changed"]:
            self.state.shown = dict(self.state.shown, changed=changed)

    def recipe_of_run(self, name):
        """Takes the recipe of an earlier run back into the editor."""
        recipe = self.runs.recipe(name)
        if recipe is None:
            return self.say("The recipe of this run cannot be read by this version.")
        self._new_recipe(recipe, recipe.steps[-1].id if recipe.steps else "")
        self.show_run(name)

    def delete_run(self, name):
        if self.running and self.running["name"] == name:
            return
        if self.compared and self.compared[0] == name:
            self.stop_comparing()
        self.runs.delete(name)
        if self.state.shown["name"] == name:
            self.result = self.ran = None
            self.state.shown, self.state.fields, self.state.key = dict(EMPTY_SHOWN), [], {"kind": ""}  # fmt: skip
            self.scene.clear(0)
            self._update_view()
        self.refresh_runs()

    def _open(self, kind):
        """Cuts a result open if what matters is inside. The next result is whole again, unless the user changed the cut."""
        axis = STEPS[kind].cut if kind in STEPS else ""
        before, self._kind_shown = getattr(self, "_kind_shown", ""), kind
        now = [list(self.state[f"cut_{a}"]) for a in "xyz"]
        if axis and kind != before and now == [[0, 100]] * 3:
            self.cut_middle(axis)
            self._opened = [list(self.state[f"cut_{a}"]) for a in "xyz"]
        elif not axis and now == getattr(self, "_opened", None):
            self.cut_nothing()

    # ---- which step, field and part

    def show_step(self, n):
        n = int(n)
        self.state.after = n
        snapshot = self.result["steps"][n]["material"]
        kinds = {f["name"]: f for f in snapshot["fields"]}
        self.state.fields = [dict(value=k, title=_field_title(f)) for k, f in kinds.items()]  # fmt: skip
        d, h = snapshot["dimensions"], snapshot["spacing"]
        size = " × ".join(f"{a * b * 1e6:.4g}" for a, b in zip(d, h))
        self.state.block_text = f"{size} µm, {' × '.join(map(str, d))} voxels"
        wanted = self.state.field if getattr(self, "_chosen", False) and self.state.field in kinds else self._best_field(n, kinds)  # fmt: skip
        self._show_field(wanted)

    def _best_field(self, n, kinds):
        """What this step is about."""
        step = STEPS.get(self.result["steps"][n]["kind"])
        made = [f for f in step.makes(self._settings_of(n)) if f.name in kinds] if step else []  # fmt: skip
        if not made:
            return next(iter(kinds), "")
        if made[0].kind == "label" and "orientation" in kinds and made[0].name in ("spin", "grain"):  # fmt: skip
            return "orientation"
        return made[0].name

    def _settings_of(self, n):
        return self.ran.steps[n].settings if self.ran else {}

    def choose_field(self, name):
        self._chosen = True
        self._show_field(name)

    def _show_field(self, name):
        field = self._field(self.result, self.state.after, name)
        self.state.field = name
        self.state.parts = [dict(value=p["name"], title=_part_title(field, p["name"])) for p in field["parts"]] if field else []  # fmt: skip
        names = [p["value"] for p in self.state.parts]
        if self.state.part not in names:
            self.state.part = "z cubic" if "z cubic" in names else names[0] if names else ""  # fmt: skip
        self._own_range = None
        self.draw()

    def choose_part(self, name):
        self.state.part = name
        self._own_range = None
        self.draw()

    @staticmethod
    def _field(result, n, name):
        if not result or n >= len(result["steps"]):
            return None
        return next((f for f in result["steps"][n]["material"]["fields"] if f["name"] == name), None)  # fmt: skip

    def set_range(self, low, high):
        """Own limits of the colour bar."""
        try:
            low, high = (float("".join(str(v).split())) for v in (low, high))
        except ValueError:
            return self.say("The limits of the colour bar have to be numbers.")
        if low < high:
            self._own_range = low, high
            self.draw()
        else:
            self.say("The lower limit of the colour bar has to be below the upper one.")

    def free_range(self):
        self._own_range = None
        self.draw()

    def draw(self):
        """Draws what the state asks for."""
        s = self.state
        field = self._field(self.result, s.after, s.field)
        if field is None:
            return
        part = next(p for p in field["parts"] if p["name"] == s.part)
        other = other_part = None
        if self.compared:
            n = min(s.after, len(self.compared[1]["steps"]) - 1)
            other = self._field(self.compared[1], n, s.field)
            other_part = next((p for p in other["parts"] if p["name"] == s.part), None) if other else None  # fmt: skip
        both = [p for p in (part, other_part) if p]
        limits, few = None, None
        if field["kind"] == "number":
            ends = [_colour_ends(p) for p in both]
            name, low, high = view.colour_map(min(a for a, _ in ends), max(b for _, b in ends))  # fmt: skip
            if self._own_range:
                low, high = self._own_range
            limits = name, low, high
        elif field["kind"] == "label" and max(p["count"] for p in both) <= 10 and s.field != "spin":  # fmt: skip
            few = sorted({v for p, run in ((part, s.shown["name"]), (other_part, s.compare)) if p for v in self._distinct(run, p)})  # fmt: skip
        cut = tuple(s[f"cut_{a}"] for a in "xyz")
        row = self.result["steps"][s.after]["material"]
        self.scene.put(0, row, self._arrays(s.shown["name"]), field, part, cut, limits, few)  # fmt: skip
        if other_part:
            there = self.compared[1]["steps"][n]["material"]
            self.scene.put(1, there, self._arrays(self.compared[0]), other, other_part, cut, limits, few)  # fmt: skip
        else:
            self.scene.clear(1)
        self.scene.settle()
        s.key = dict(self._key(field, part, limits, few), both=other_part is not None)
        words = [field["meaning"], field["note"]]
        if self.compared and not other_part:
            words.append(
                f"the other run has no '{_field_title(field)}' after this step"
            )
        s.field_note = "; ".join(filter(None, words))
        self._update_view()

    def _distinct(self, run, part):
        import numpy as np

        return [int(v) for v in np.unique(bridge.load(self._arrays(run), part["file"]))]

    def _key(self, field, part, limits, few):
        if field["kind"] == "number":
            name, low, high = limits
            unit = units.shown(field["unit"])
            return dict(kind="bar", css=view.css_gradient(name), low=units.short(low), high=units.short(high), middle=units.short((low + high) / 2), unit=unit,
                        title=_part_title(field, part["name"]) if part["name"] else field["name"], own=self._own_range is not None,
                        words=f"smallest {units.text(part['low'], field['unit'])}, mean {units.text(part['mean'], field['unit'])}, largest {units.text(part['high'], field['unit'])}"
                        + (f"; {units.plain(part['bad'])} voxels without a number" if part["bad"] else ""))  # fmt: skip
        if few is not None:
            colours = ["rgb({},{},{})".format(*view.FEW[n % len(view.FEW)]) for n in range(len(few))]  # fmt: skip
            return dict(kind="few", items=[dict(colour=c, text=str(v)) for c, v in zip(colours, few)])  # fmt: skip
        if field["name"] == "orientation":
            cell = part["name"].split()[1]
            return dict(kind="ipf", cell=cell, axis=part["name"][0], **_ipf(cell))
        if field["kind"] == "label":
            what = "different orientations (spins)" if field["name"] == "spin" else "different numbers"  # fmt: skip
            extra = ". Black: liquid (spin 0)" if field["name"] == "spin" and part["low"] == 0 else ""  # fmt: skip
            return dict(kind="many", words=f"{units.plain(part['count'])} {what}, one colour each{extra}")  # fmt: skip
        return dict(kind="")

    def _cut_changed(self, **_):
        if self.result:
            self.draw()

    def cut_middle(self, axis):
        """Keeps one half, so that one looks at the middle of the block."""
        for a in "xyz":
            half = [50, 100] if a == "y" else [0, 50]
            self.state[f"cut_{a}"] = half if a == axis else [0, 100]
        self.draw()

    def cut_nothing(self):
        for a in "xyz":
            self.state[f"cut_{a}"] = [0, 100]
        self.draw()

    # ---- camera

    def look_from(self, where):
        self.scene.look_from(where)
        self._update_view()

    def zoom(self, factor):
        self.scene.zoom(factor)
        self._update_view()

    def turn(self, right, up):
        self.scene.turn(right, up)
        self._update_view()

    def _update_view(self):
        if self.ctrl.view_update.exists():
            self.ctrl.view_update()

    # ---- curves

    def _draw_curves(self):
        """The curves of the run, with those of the run it is compared with as a second line."""
        own = [c for s in (self.result or {"steps": []})["steps"] for c in s["curves"]]
        other = [c for s in self.compared[1]["steps"] for c in s["curves"]] if self.compared else []  # fmt: skip
        lines = []
        if own:
            title = own[-1]["title"]
            mine = [c for c in own if c["title"] == title][-3:]
            lines = [(c, c["series"] or self.state.shown["when"]) for c in mine]
            if len(mine) == 1:
                lines += [(c, _split_name(self.compared[0])[0]) for c in other if c["title"] == title][-1:]  # fmt: skip
        series = [dict(name=name if len(lines) > 1 else "", x=c["x"]["values"], y=c["y"]["values"], x_label=charts.label(c["x"]), y_label=charts.label(c["y"])) for c, name in lines]  # fmt: skip
        title = lines[0][0]["title"] if lines else ""
        self.state.big_chart = charts.curve(series, 760, 430, title)
        self.state.table = [dict(name=s["name"], x=s["x_label"], y=s["y_label"], rows=[[units.short(a), units.short(b)] for a, b in zip(s["x"], s["y"])]) for s in series]  # fmt: skip
        self.state.shown = dict(self.state.shown, chart=charts.curve(series, title=title), chart_title=title, legend=charts.legend([s["name"] for s in series]) if len(series) > 1 else [])  # fmt: skip

    # ---- two runs

    def compare_with(self, name):
        if name == self.state.shown["name"]:
            return
        try:
            result, recipe = self.runs.result(name), self.runs.recipe(name)
        except (OSError, ValueError):
            return self.say("This run cannot be read.")
        if not result["steps"]:
            return self.say("This run has no results to compare with.")
        self.compared = name, result, recipe
        self.state.compare = name
        when, title = _split_name(name)
        self.state.compare_title = f"{when} {title}"
        self.state.differences = differences(self.ran, recipe)
        self._draw_curves()
        self.draw()

    def stop_comparing(self):
        self.compared = None
        self.state.compare, self.state.compare_title, self.state.differences = "", "", []  # fmt: skip
        self._draw_curves()
        self.draw()

    # --------------------------------------------------------------------------------- start and end

    async def loop(self, **_):
        """Runs next to the server for as long as it lives, and ends it."""
        while not self._leaving:
            with self.state:
                try:
                    self.tick()
                except Exception as problem:  # the loop must go on
                    self.say(f"Something went wrong in the interface: {problem}")
            await asyncio.sleep(0.1)
        await asyncio.sleep(
            0.5
        )  # the page shows a last word before the connection ends
        await self.server.stop()

    def quit(self):
        """Ends the program. The loop stops the server: from here it would wait for this very call to return."""
        self.state.dialog, self.state.gone = "", True
        self.leave()

    def leave(self):
        """For the end of the program in any other way."""
        self._leaving = True
        self.worker.leave()


# ------------------------------------------------------------------------------------------- words


def differences(a, b):
    """How recipe b differs from a, in words."""
    if a is None or b is None:
        return []
    out = []
    if [s.kind for s in a.steps] != [s.kind for s in b.steps]:
        return ["The recipes have different steps."]
    for n, (s, t) in enumerate(zip(a.steps, b.steps), 1):
        for setting in s.step.settings:
            old, new = s.settings[setting.name], t.settings[setting.name]
            if old != new:
                unit = units.shown(setting.unit)
                words = [App._typed(setting, v) + (f" {unit}" if unit else "") for v in (old, new)]  # fmt: skip
                out.append(f"Step {n}, {setting.label}: left {words[0]}, right {words[1]}")  # fmt: skip
    return out or ["The recipes are the same."]


def _size(shape):
    if shape is None:
        return ""
    edges = " × ".join(f"{d * shape.voxel * 1e6:.4g}" for d in shape.dimensions)
    return f"{edges} µm, {units.plain(shape.points)} voxels"


def _field_title(field):
    names = {"orientation": "orientation colours"}
    return names.get(field["name"], field["name"].replace("_", " "))


def _part_title(field, name):
    if field["name"] == "orientation" and " " in name:
        axis, cell = name.split()
        return f"along {axis}, {'cubic' if cell == 'cubic' else 'hexagonal'}"
    return f"{field['name'].replace('_', ' ')}, {name}" if name else field["name"].replace("_", " ")  # fmt: skip


def _split_name(name):
    """2026-12-22 14.05.33 Pull test -> 22 Dec 14:05:33, Pull test"""
    try:
        when = time.strptime(name[:19], "%Y-%m-%d %H.%M.%S")
        return f"{when.tm_mday} {time.strftime('%b', when)} {time.strftime('%H:%M:%S', when)}", name[20:]  # fmt: skip
    except ValueError:
        return "", name


def _duration(seconds):
    if seconds < 10:
        return f"{seconds:.1f} s"
    if seconds < 120:
        return f"{seconds:.0f} s"
    return f"{int(seconds // 60)} min {int(seconds % 60)} s"


_KEYS = {}


def _ipf(cell):
    if cell not in _KEYS:
        png, corners = bridge.ipf_key(cell)
        _KEYS[cell] = dict(image="data:image/png;base64," + base64.b64encode(png).decode(), corners=[dict(text=t, x=x, y=y) for t, x, y in corners])  # fmt: skip
    return _KEYS[cell]


def _drives():
    if os.name != "nt":
        return ["/"]
    if hasattr(os, "listdrives"):
        return os.listdrives()
    return [f"{c}:\\" for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")]


def _sentence(text):
    """With a capital and a full stop. Names from code keep their first letter."""
    text = text.strip()
    if text.split(" ")[0].strip(",.:;").isalpha():
        text = text[:1].upper() + text[1:]
    return text + ("" if text[-1:] in ".!?" else ".")


def _colour_ends(part):
    """Where the colours of a part end: at 1 and 99 % of its voxels if a few lie far outside of that."""
    low, high = part["low"], part["high"]
    first, last = part.get("most", (low, high))
    return (first, last) if 0 < 1.5 * (last - first) < high - low else (low, high)


def _texture_words(steps):
    """The pole figures of the last step that has some, and what to make of them."""
    found = [s["texture"] for s in steps if s.get("texture")]
    if not found:
        return {"figures": []}
    last = found[-1]
    words = f"Of {last['of']}, {units.plain(last['grains'])} grains. x to the right, y up, z towards you. Cubic crystals."
    if last["chance"] is None:
        return dict(last, words=words, verdict="")
    chance = f"The same grains turned at random reach up to {last['chance']:.1f}"
    more = last["highest"] > last["chance"]
    verdict = f"{chance}, so {'the peaks are more than chance' if more else 'this can be chance: use more grains to see a texture'}."
    return dict(last, words=words, verdict=verdict)
