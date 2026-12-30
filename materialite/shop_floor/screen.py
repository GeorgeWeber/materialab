# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""The layout: what is where on the screen. Everything it shows is in `server.state`, everything it calls in `App`."""

from trame.ui.vuetify3 import VAppLayout
from trame.widgets import client, html, vtk
from trame.widgets import vuetify3 as v3

from .style import STYLE

# trame takes the key out of the address; with it, reloading the page works. Ctrl+Enter runs the recipe,
# after leaving the field, so that what was just typed counts. Without the pause the message to run overtakes the
# one with the new value.
ON_OPENING = """
window.history.replaceState(null, '', address);
window.addEventListener('keydown', (e) => {
  if (e.ctrlKey && e.key === 'Enter') {
    window.document.activeElement.blur();
    window.setTimeout(() => window.document.getElementById('run-button')?.click(), 50)
  }
})
""".replace("\n", " ")

# trame would cover the page with "Connection closed"; this takes the place of the page
ON_ENDING = """
window.document.body.style.cssText = 'background: white; color: #1d2126; font: 15px system-ui; text-align: center; padding-top: 30vh';
window.document.body.innerHTML = '<h1>Shop Floor has ended</h1><p>You can close this tab. Your runs are kept.</p>'
""".replace("\n", " ")

ON_COPYING = """
window.navigator.clipboard.writeText(script).then(
  () => { copied = 'Copied.' },
  () => {
    window.getSelection().selectAllChildren(window.document.getElementById('script'));
    copied = 'This browser does not let the page copy. The script is selected: press Ctrl+C.'
  }
)
""".replace("\n", " ")


def raw(**attributes):
    """Attributes that trame does not know, bound to an expression: aria_label="s.title"."""
    return [f''':{k.rstrip("_").replace("_", "-")}="{v}"''' for k, v in attributes.items()]  # fmt: skip


def icon(name, size=18, **kwargs):
    """name: of a picture, or a tuple with an expression that gives one."""
    return v3.VIcon(icon=name, size=size, **kwargs)


def button(text, click, icon_name="", kind="", **kwargs):
    """An ordinary button with words on it."""
    with html.Button(click=click, classes=f"b {kind}", type="button", **kwargs) as b:
        if icon_name:
            icon(icon_name)
        if text:
            html.Span(text)
    return b


def tool(name, words, click, **kwargs):
    """A button that is only a picture: its words are read out and shown on pointing at it."""
    more = kwargs.pop("raw_attrs", [])
    with html.Button(click=click, classes="tool", type="button", raw_attrs=[f'title="{words}"', f'aria-label="{words}"', *more], **kwargs):  # fmt: skip
        icon(name)


def select(value, rows, change, words="", **more):
    """A list to choose from. value and rows are expressions; each row has a value and a title."""
    # `html.Select` does not know the attribute value and would drop it without a word
    attributes = [*raw(value=value, **more), *([f'aria-label="{words}"'] if words else [])]  # fmt: skip
    with html.Select(change=change, raw_attrs=attributes) as s:
        html.Option("{{ x.title }}", v_for=f"x in {rows}", key="x.value", value=("x.value",))  # fmt: skip
    return s


def build(app):
    """Makes the page for an `App`."""
    ctrl = app.ctrl
    with VAppLayout(app.server) as layout:
        client.Style(STYLE)
        client.ClientTriggers(mounted=ON_OPENING)
        client.ClientStateChange(value="gone", change=ON_ENDING)
        with layout.root:
            with html.Div(classes="page"):
                _top(app)
                with html.Div(classes="columns"):
                    _left(app)
                    _middle(app, ctrl)
                    _right(app)
                _bottom(app)
                _start(app)
                _dialogs(app)
    return layout


# --------------------------------------------------------------------------------------------- top


def _top(app):
    with html.Header(classes="top"):
        with html.Button(click=app.show_start, classes="brand", type="button", raw_attrs=['title="To the first page"']):  # fmt: skip
            icon("mdi-cube-scan", size=22)
            html.Span("Shop Floor")
        with html.Template(v_if="page == 'work'"):
            html.Input(type="text", classes="title", value=("recipe_name",), change=(app.set_name, "[$event.target.value]"),
                       raw_attrs=['aria-label="Name of the recipe"', 'title="Name of the recipe"'])  # fmt: skip
            button("New", app.show_start, "mdi-file-plus-outline", "flat")
            button("Open", (app.choose_file, "['recipe']"), "mdi-folder-open-outline", "flat")  # fmt: skip
            button("Save", (app.choose_file, "['save']"), "mdi-content-save-outline", "flat")  # fmt: skip
            button("Script", app.show_script, "mdi-language-python", "flat", raw_attrs=['title="This recipe as a Python script"'])  # fmt: skip
            button("Undo", app.undo, "mdi-undo", "flat", disabled=("!can_undo",))
        html.Span(classes="grow")
        with html.Span(classes="machine", raw_attrs=['title="The graphics card for the models that need one"']):  # fmt: skip
            icon(("machine_ok ? 'mdi-expansion-card' : 'mdi-expansion-card-variant'",))
            html.Span("{{ machine_text }}")
        with html.Template(v_if="page == 'work'"):
            with html.Button(v_if="!active", click=app.run, classes="b main", type="button", disabled=("!can_run || !steps.length",),
                             raw_attrs=['id="run-button"', 'title="Run the recipe (Ctrl+Enter)"']):  # fmt: skip
                icon("mdi-play")
                html.Span("{{ can_run ? 'Run' : 'Starting ...' }}")
            with html.Button(v_else=True, click=app.stop, classes="b stop", type="button"):  # fmt: skip
                icon("mdi-stop")
                html.Span("Stop")
        tool("mdi-help-circle-outline", "Help", "dialog = 'help'")
        tool("mdi-power", "End the program", "dialog = 'quit'")


# -------------------------------------------------------------------------------------------- left


def _left(app):
    with html.Section(classes="left", raw_attrs=['aria-label="Recipe"']):
        with html.Div(classes="head"):
            html.H2("Recipe")
            html.Span(classes="grow")
            with html.Label(classes="check small"):
                html.Input(type="checkbox", v_model="show_help")
                html.Span("Explain settings")
        with html.Div(classes="scroll"):
            with html.Div(v_if="!steps.length", classes="empty"):
                html.P("A recipe is a list of steps: make or open a material, then change it and run models on it.")  # fmt: skip
            with html.Div(v_for="s in steps", key="s.id", classes=("['step', s.open ? 'open' : '', s.level]",)):  # fmt: skip
                _step(app)
            button("Add a step", "dialog = 'add'", "mdi-plus", "wide")


def _step(app):
    with html.Button(classes="bar", type="button", click=(app.toggle_step, "[s.id]"), raw_attrs=raw(aria_expanded="s.open")):  # fmt: skip
        with html.Span(classes=("['count', s.status]",)):
            icon("mdi-check", v_if="s.status == 'done' || s.status == 'kept'", size=15)
            v3.VProgressCircular(v_else_if="s.status == 'running'", indeterminate=True, size=16, width=2)  # fmt: skip
            icon("mdi-close", v_else_if="s.status == 'failed'", size=15)
            html.Span("{{ s.number }}", v_else=True)
        with html.Span(classes="names"):
            html.Span("{{ s.title }}", classes="name")
            html.Span("{{ s.brief }}", v_if="!s.open && s.brief", classes="brief")
        icon("mdi-alert-circle", v_if="s.level == 'error'", classes="bad", raw_attrs=['title="Something has to be put right"'])  # fmt: skip
        icon("mdi-alert", v_if="s.level == 'warning'", classes="care", raw_attrs=['title="There is a warning"'])  # fmt: skip
        icon(("s.open ? 'mdi-chevron-up' : 'mdi-chevron-down'",))
    with html.Div(v_if="s.open", classes="form"):
        html.P("{{ s.purpose }}", classes="purpose")
        html.P("{{ s.note }}", v_if="s.note", classes="purpose note")
        with html.Div(v_for="p in s.problems", key="p.index", classes=("['problem', p.level]",)):  # fmt: skip
            icon(("p.level == 'error' ? 'mdi-alert-circle' : p.level == 'warning' ? 'mdi-alert' : 'mdi-information-outline'",))  # fmt: skip
            with html.Div():
                html.Span("{{ p.text }}")
                with html.Div(v_if="p.fixes.length", classes="fixes"):
                    with html.Button(v_for="(f, n) in p.fixes", key="n", classes="b small", type="button", click=(app.apply_fix, "[p.index, n]")):  # fmt: skip
                        html.Span("{{ f }}")
        with html.Div(v_for="r in s.basic", key="r.name"):
            _setting(app)
        with html.Details(v_if="s.more_count", raw_attrs=raw(open="s.more_wrong || undefined")):  # fmt: skip
            html.Summary("Advanced ({{ s.more_count }}){{ s.more_changed ? ', ' + s.more_changed + ' changed' : '' }}")  # fmt: skip
            with html.Div(v_for="g in s.more", key="g.name"):
                html.H4("{{ g.name }}", v_if="s.more.length > 1")
                with html.Div(v_for="r in g.rows", key="r.name"):
                    _setting(app)
        with html.Div(classes="tools"):
            tool("mdi-arrow-up", "Move up", (app.move_step, "[s.id, -1]"), disabled=("s.first",))  # fmt: skip
            tool("mdi-arrow-down", "Move down", (app.move_step, "[s.id, 1]"), disabled=("s.last",))  # fmt: skip
            tool("mdi-content-copy", "Copy this step", (app.copy_step, "[s.id]"), disabled=("s.starts",))  # fmt: skip
            tool("mdi-delete-outline", "Remove this step", (app.remove_step, "[s.id]"))
            html.Span("{{ s.makes }}", v_if="s.makes", classes="makes")


def _setting(app):
    """One line of a form. In the loop: s is the step, r the setting."""
    change = (app.set_value, "[s.id, r.name, $event.target.value]")
    name = "s.id + r.name"
    html.H4("{{ r.head }}", v_if="r.head")
    with html.Div(classes=("['row', r.kind, r.message ? r.level : '']",)):
        with html.Label(raw_attrs=raw(for_=name, title="r.help"), classes="label"):
            html.Span("{{ r.label }}")
            html.Span("changed", v_if="r.changed && !['file','item','sizes','field'].includes(r.kind)", classes="dot", raw_attrs=raw(title="'Standard: ' + r.standard + ' ' + r.unit"))  # fmt: skip
        with html.Span(classes="field"):
            html.Input(v_if="['number','integer','text','name'].includes(r.kind)", type="text", value=("r.value",), change=change, raw_attrs=[*raw(id=name, placeholder="r.empty", inputmode="['text','name'].includes(r.kind) ? 'text' : 'decimal'"), 'autocomplete="off"', 'spellcheck="false"'])  # fmt: skip
            with html.Span(v_if="['choice','field','item'].includes(r.kind)"):
                select("r.value", "r.choices", change, id=name)
            html.Input(v_if="r.kind == 'switch'", type="checkbox", raw_attrs=raw(id=name, checked="r.value"), change=(app.set_value, "[s.id, r.name, $event.target.checked]"))  # fmt: skip
            with html.Span(
                v_if="r.kind == 'sizes' || r.kind == 'place'", classes="three"
            ):
                html.Input(v_for="(x, n) in r.values", key="n", type="text", value=("x",), change=(app.set_value, "[s.id, r.name, $event.target.value, n]"),
                           raw_attrs=[*raw(id="n ? undefined : " + name, aria_label="r.label + ', ' + 'xyz'[n]"), 'autocomplete="off"'])  # fmt: skip
            with html.Span(v_if="r.kind == 'file'", classes="file"):
                html.Input(type="text", value=("r.value",), change=change, raw_attrs=[*raw(id=name, title="r.value"), 'placeholder="No file chosen"'])  # fmt: skip
                button("Choose", (app.choose_file, "['file', s.id, r.name]"), "", "small")  # fmt: skip
            html.Span("{{ r.unit }}", v_if="r.unit", classes="unit")
        html.Div("{{ r.help }}", v_if="r.help", v_show="show_help", classes="help")
        html.Div("{{ r.help }}", v_if="r.help && !show_help", classes="help focus")
        with html.Div(v_if="r.message", classes="message"):
            html.Span("{{ r.message }}")
            with html.Button(v_for="f in r.fixes", key="f.label", classes="b small", type="button", click=(app.apply_fix, "[f.index, f.n]")):  # fmt: skip
                html.Span("{{ f.label }}")


def _middle(app, ctrl):
    with html.Section(classes="middle", raw_attrs=['aria-label="3D view"']):
        with html.Div(classes="head", v_show="fields.length"):
            with html.Label():
                html.Span("After ")
                select("after", "shown.steps", (app.show_step, "[$event.target.value]"))  # fmt: skip
            with html.Label():
                html.Span("Show ")
                select("field", "fields", (app.choose_field, "[$event.target.value]"))  # fmt: skip
            with html.Span(v_if="parts.length > 1"):
                select("part", "parts", (app.choose_part, "[$event.target.value]"), "Component")  # fmt: skip
            html.Span(classes="grow")
            button("ParaView", (app.choose_file, "['vti']"), "mdi-export-variant", "flat small", raw_attrs=['title="Save all fields of this step for ParaView (.vti)"'])  # fmt: skip
        with html.Div(classes="picture"):
            # trame's own view: the one of PyVista moved to a package of its own in version 0.49
            the_view = vtk.VtkRemoteView(app.scene.plotter.render_window, interactive_ratio=1, style="width: 100%; height: 100%;")  # fmt: skip
            ctrl.on_server_ready.add(the_view.update)
            ctrl.view_update.add(the_view.update)
            with html.Div(v_if="!fields.length", classes="nothing"):
                icon("mdi-cube-outline", size=54)
                html.P("{{ active ? 'Calculating ...' : 'Nothing to show yet. Press Run.' }}")  # fmt: skip
            with html.Div(
                v_if="shown.changed && fields.length",
                classes=("['notice', key.both ? 'higher' : '']",),
            ):
                html.Span("{{ shown.changed }}")
            with html.Template(v_if="key.both"):
                html.Div(classes="divide")
                html.Div("{{ shown.when }} {{ shown.title }}", classes="which first")
                html.Div("{{ compare_title }}", classes="which second")
            with html.Div(v_if="fields.length", classes="camera"):
                tool("mdi-cube-outline", "View from a corner", (app.look_from, "['corner']"))  # fmt: skip
                for a in "xyz":
                    with html.Button(click=(app.look_from, f"['{a}']"), classes="tool", type="button", raw_attrs=[f'title="View along {a}"', f'aria-label="View along {a}"']):  # fmt: skip
                        html.Span(a)
                tool("mdi-rotate-left", "Turn left", (app.turn, "[-15, 0]"))
                tool("mdi-rotate-right", "Turn right", (app.turn, "[15, 0]"))
                tool("mdi-magnify-plus-outline", "Closer", (app.zoom, "[1.25]"))
                tool("mdi-magnify-minus-outline", "Farther", (app.zoom, "[0.8]"))
            with html.Div(v_if="key.kind == 'ipf'", classes="ipf"):
                with html.Div(classes="triangle"):
                    html.Img(src=("key.image",), raw_attrs=['alt="Colour key for crystal directions"'])  # fmt: skip
                    html.Span("{{ c.text }}", v_for="c in key.corners", key="c.text", style=("{left: 100 * c.x + '%', top: c.y < 0.5 ? '-13px' : '100%'}",))  # fmt: skip
                html.Div("Crystal direction along {{ key.axis }}", classes="quiet")
        with html.Div(classes="under", v_show="fields.length"):
            with html.Div(classes="key"):
                with html.Template(v_if="key.kind == 'bar'"):
                    html.B("{{ key.title }}{{ key.unit ? ' in ' + key.unit : '' }}")
                    html.Input(type="text", classes="end", value=("key.low",), change=(app.set_range, "[$event.target.value, key.high]"), raw_attrs=['aria-label="Lower end of the colour bar"', 'title="Lower end of the colour bar"'])  # fmt: skip
                    html.Div(classes="gradient", style=("{background: key.css}",))
                    html.Input(type="text", classes="end", value=("key.high",), change=(app.set_range, "[key.low, $event.target.value]"), raw_attrs=['aria-label="Upper end of the colour bar"', 'title="Upper end of the colour bar"'])  # fmt: skip
                    html.Span("{{ key.unit }}")
                    button("Reset", app.free_range, "", "small flat", v_if="key.own")
                    html.Div("{{ key.words }}", classes="quiet full")
                with html.Template(v_if="key.kind == 'few'"):
                    with html.Span(
                        v_for="x in key.items", key="x.text", classes="chip"
                    ):
                        html.I(style=("{background: x.colour}",))
                        html.Span("{{ x.text }}")
                html.Span("{{ key.words }}", v_if="key.kind == 'many'")
                html.Div("{{ field_note }}", v_if="field_note", classes="quiet full")
            with html.Div(classes="cuts"):
                html.Span("Keep")
                for a in "xyz":
                    with html.Span(classes="cut"):
                        html.Span(a)
                        v3.VRangeSlider(v_model=f"cut_{a}", min=0, max=100, step=1, density="compact", hide_details=True, thumb_size=12, track_size=3, color="#257de0",
                                        raw_attrs=[f'aria-label="Part of the block to keep along {a}, in percent"'])  # fmt: skip
                    tool("mdi-content-cut", f"Cut through the middle across {a}", (app.cut_middle, f"['{a}']"))  # fmt: skip
                button("All", app.cut_nothing, "", "small flat")
                html.Span("{{ block_text }}", classes="quiet")


# ------------------------------------------------------------------------------------------- right


def _right(app):
    with html.Section(classes="right", raw_attrs=['aria-label="Result"']):
        with html.Div(classes="scroll"):
            with html.Template(v_if="shown.name"):
                with html.Div(classes="head"):
                    html.H2("Result")
                    html.Span(classes="grow")
                    html.Span("{{ shown.when }}", classes="quiet")
                with html.Div(classes=("['state', shown.status]",)):
                    icon(("({done: 'mdi-check-circle', stopped: 'mdi-stop-circle-outline'})[shown.status] || 'mdi-alert-circle'",))  # fmt: skip
                    html.B(
                        "{{ shown.words && !shown.problem ? shown.words : shown.problem }}"
                    )
                    html.Span("in {{ shown.seconds }}", v_if="shown.status == 'done'")
                with html.Details(v_if="shown.details"):
                    html.Summary("Details")
                    html.Pre("{{ shown.details }}")
                with html.Div(v_for="(c, n) in shown.cautions", key="n", classes="problem warning"):  # fmt: skip
                    icon("mdi-alert")
                    html.Span("{{ c }}")
                with html.Div(v_if="shown.chart", classes="chart"):
                    with html.Div(classes="head"):
                        html.H3("{{ shown.chart_title }}")
                        html.Span(classes="grow")
                        tool("mdi-arrow-expand", "Larger, and as a table", "dialog = 'chart'")  # fmt: skip
                    html.Div(v_html="shown.chart")
                    with html.Div(classes="legend"):
                        with html.Span(v_for="x in shown.legend", key="x.name"):
                            html.I(style=("{borderTop: '3px ' + (x.dash ? 'dashed ' : 'solid ') + x.colour}",))  # fmt: skip
                            html.Span("{{ x.name }}")
                with html.Table(v_if="shown.numbers.length", classes="numbers"):
                    with html.Tr(v_for="(x, n) in shown.numbers", key="n"):
                        html.Td("{{ x.label }}")
                        html.Td("{{ x.text }}")
                with html.Div(v_if="shown.texture.figures.length", classes="texture"):
                    html.H3("Pole figures")
                    with html.Div(classes="poles"):
                        with html.Div(v_for="f in shown.texture.figures", key="f.name"):
                            html.Img(raw_attrs=raw(src="f.image", alt="'Pole figure ' + f.name"))
                            html.Div("{{ '{' + f.name + '}' }}")
                            html.Div("up to {{ f.peak.toFixed(1) }}", classes="quiet")
                    with html.Div(classes="scale"):
                        html.Span("0")
                        html.I()
                        html.Span("{{ shown.texture.highest.toFixed(1) }} × random")
                    html.P("{{ shown.texture.words }} {{ shown.texture.verdict }}", classes="quiet")
            with html.Div(v_if="compare", classes="differences"):
                with html.Div(classes="head"):
                    html.H3("Compared with")
                    html.Span(classes="grow")
                    button("End", app.stop_comparing, "", "small")
                html.Div("Right half: {{ compare_title }}")
                with html.Ul():
                    html.Li("{{ d }}", v_for="d in differences", key="d")
            with html.Div(classes="runs"):
                html.H3("Runs")
                html.P("Results appear here. They are kept until you delete them.", v_if="!run_list.length", classes="quiet")  # fmt: skip
                with html.Div(v_for="r in run_list", key="r.name", classes=("['run', r.name == shown.name ? 'now' : '']",)):  # fmt: skip
                    with html.Button(type="button", classes="names", click=(app.show_run, "[r.name]"), raw_attrs=raw(title="'Show ' + r.title")):  # fmt: skip
                        html.Span("{{ r.title }}", classes="name")
                        html.Span("{{ r.when }}, {{ r.words.toLowerCase() }}{{ r.name == shown.name ? ', now shown' : '' }}", classes="brief")  # fmt: skip
                    tool("mdi-compare", "Put next to the result shown", (app.compare_with, "[r.name]"), v_if="r.name != shown.name && r.usable && shown.name")  # fmt: skip
                    tool("mdi-file-restore-outline", "Take this recipe back into the editor", (app.recipe_of_run, "[r.name]"))  # fmt: skip
                    tool("mdi-delete-outline", "Delete this run", "doomed = r; dialog = 'delete'")  # fmt: skip


# ------------------------------------------------------------------------------------------ bottom


def _bottom(app):
    with html.Footer(classes="bottom"):
        with html.Template(v_if="active"):
            v3.VProgressLinear(indeterminate=("share === null",), model_value=("share || 0",), height=6, color="#257de0", rounded=True, style="max-width: 260px", raw_attrs=['aria-label="Progress"'])  # fmt: skip
            html.Span("{{ progress_text }}{{ share === null ? '' : ', ' + share + '%' }}")  # fmt: skip
            html.Span("{{ elapsed }}", classes="quiet")
        with html.Button(v_else=True, type="button", classes=("['verdict', verdict_tone]",), click="dialog = 'problems'", disabled=("!problems.length",)):  # fmt: skip
            icon(("({bad: 'mdi-alert-circle', care: 'mdi-alert', good: problems.length ? 'mdi-information-outline' : 'mdi-check-circle-outline'})[verdict_tone]",))  # fmt: skip
            html.Span("{{ verdict }}")
        html.Span("{{ message }}", classes="said", raw_attrs=['role="status"'])
        html.Span(classes="grow")
        button("Log", "dialog = 'log'", "mdi-text-long", "small flat")


# ------------------------------------------------------------------------------------- first page


def _start(app):
    with html.Div(v_if="page == 'start'", classes="start"):
        with html.Div(classes="inner"):
            html.H1("What would you like to do?")
            html.P("Pick an example and press Run. Then change its settings and run it again.", classes="quiet")  # fmt: skip
            with html.Div(classes="cards"):
                with html.Button(v_for="t in templates", key="t.key", type="button", classes="card", click=(app.use_template, "[t.key]")):  # fmt: skip
                    with html.Span(classes="card-head"):
                        icon(("t.icon",), size=24)
                        html.B("{{ t.title }}")
                    html.Span("{{ t.text }}")
                    html.Span("Shows: {{ t.gives }}", classes="quiet")
                    with html.Span(classes="tags"):
                        html.Span("{{ t.time }}", classes="tag plain")
                        html.Span("{{ machine_ok ? 'graphics card' : 'needs a graphics card' }}", v_if="t.gpu", classes=("['tag', machine_ok ? 'plain' : 'missing']",))  # fmt: skip
            with html.Div(classes="others"):
                button("Empty recipe", app.start_empty, "mdi-file-plus-outline")
                button("Open a recipe", (app.choose_file, "['recipe']"), "mdi-folder-open-outline")  # fmt: skip
                button("Back to the recipe", "page = 'work'", "mdi-arrow-left", v_if="steps.length")  # fmt: skip
            with html.Div(v_if="run_list.length"):
                html.H2("Earlier runs")
                with html.Div(classes="earlier"):
                    with html.Button(v_for="r in run_list.slice(0, 6)", key="r.name", type="button", classes="b", click=(app.recipe_of_run, "[r.name]")):  # fmt: skip
                        html.Span("{{ r.title }}")
                        html.Span("{{ r.when }}, {{ r.words.toLowerCase() }}", classes="quiet")  # fmt: skip


# ----------------------------------------------------------------------------------------- dialogs


def _dialog(name, title, width=640):
    """A window on top. Escape and the cross close it."""
    box = v3.VDialog(model_value=(f"dialog == '{name}'",), update_modelValue="$event || (dialog = '')", max_width=width, scrollable=True, transition=False)  # fmt: skip
    with box:
        card = html.Div(classes="dialog", raw_attrs=['role="dialog"', *([] if "{" in title else [f'aria-label="{title}"'])])  # fmt: skip
        with card, html.Div(classes="head"):
            html.H2(title)
            html.Span(classes="grow")
            tool("mdi-close", "Close", "dialog = ''")
    return card


def _dialogs(app):
    with _dialog("add", "Add a step", 860):
        with html.Div(classes="scroll"):
            with html.Div(v_for="g in catalogue", key="g.name", classes="group"):
                html.H3("{{ g.words }}")
                with html.Div(classes="cards small"):
                    with html.Button(v_for="k in g.rows", key="k.kind", type="button", classes="card", click=(app.add_step, "[k.kind]")):  # fmt: skip
                        html.B("{{ k.title }}")
                        html.Span("{{ k.purpose }}")
                        html.Span("Needs: {{ k.needs }}", v_if="k.needs", classes="quiet")  # fmt: skip
                        html.Span("Takes the place of step 1", v_if="k.starts && steps.length && steps[0].starts", classes="quiet")  # fmt: skip
    with _dialog("problems", "Before running"):
        with html.Div(classes="scroll"):
            html.P("Nothing is wrong. Press Run.", v_if="!problems.length")
            with html.Div(v_for="p in problems", key="p.index", classes=("['problem', p.level]",)):  # fmt: skip
                icon(("p.level == 'error' ? 'mdi-alert-circle' : p.level == 'warning' ? 'mdi-alert' : 'mdi-information-outline'",))  # fmt: skip
                with html.Div():
                    html.Span("{{ p.where ? p.where + ': ' : '' }}{{ p.text }}")
                    with html.Div(classes="fixes"):
                        with html.Button(v_for="(f, n) in p.fixes", key="n", classes="b small", type="button", click=(app.apply_fix, "[p.index, n]")):  # fmt: skip
                            html.Span("{{ f }}")
                        with html.Button(v_if="p.step", classes="b small flat", type="button", click=(app.go_to, "[p.step]")):  # fmt: skip
                            html.Span("Go to the step", click="dialog = ''")
    with _dialog("script", "This recipe as a Python script", 860):
        html.P("Ordinary materialite calls. The script gives the same result as Run.", classes="quiet")  # fmt: skip
        html.Pre("{{ script }}", classes="code scroll", raw_attrs=['id="script"', 'tabindex="0"'])  # fmt: skip
        with html.Div(classes="buttons"):
            html.Span("{{ copied }}", classes="quiet", raw_attrs=['role="status"'])
            button("Copy", ON_COPYING, "mdi-content-copy")
            button("Save as a file", (app.choose_file, "['script']"), "mdi-content-save-outline")  # fmt: skip
    with _dialog("browse", "{{ browse.title }}", 680):
        with html.Div(classes="head"):
            tool("mdi-arrow-up", "Folder above", (app.browse_to, "[browse.up || '']"), disabled=("browse.top",))  # fmt: skip
            html.Input(type="text", classes="path", value=("browse.folder",), change=(app.browse_to, "[$event.target.value]"), raw_attrs=['aria-label="Folder"'])  # fmt: skip
        with html.Div(classes="scroll entries"):
            with html.Button(v_for="e in browse.entries", key="e.path", type="button", click=(app.browse_pick, "[e.path, e.folder]")):  # fmt: skip
                icon(("e.folder ? 'mdi-folder-outline' : 'mdi-file-outline'",))
                html.Span("{{ e.name }}")
            html.P("Nothing here that can be opened.", v_if="!browse.entries.length", classes="quiet")  # fmt: skip
        html.Div(
            "{{ browse.message }}", v_if="browse.message", classes="problem warning"
        )
        with html.Div(v_if="browse.action == 'Save'", classes="buttons"):
            html.Input(type="text", classes="path", v_model="browse.name", raw_attrs=['aria-label="Name of the file"'])  # fmt: skip
            button("Save", (app.browse_done, "[browse.name]"), "", "main", v_if="!browse.ask")  # fmt: skip
            button("Write over it", (app.browse_done, "[browse.name, true]"), "", "stop", v_if="browse.ask")  # fmt: skip
    with _dialog("chart", "Curve", 860), html.Div(classes="scroll"):
        html.Div(v_html="big_chart", classes="chart")
        with html.Div(classes="legend"):
            with html.Span(v_for="x in shown.legend", key="x.name"):
                html.I(style=("{borderTop: '3px ' + (x.dash ? 'dashed ' : 'solid ') + x.colour}",))  # fmt: skip
                html.Span("{{ x.name }}")
        with html.Div(classes="tables"):
            with html.Table(v_for="(t, n) in table", key="n", classes="numbers"):
                html.Caption("{{ t.name }}")
                with html.Tr():
                    html.Th("{{ t.x }}")
                    html.Th("{{ t.y }}")
                with html.Tr(v_for="(x, m) in t.rows", key="m"):
                    html.Td("{{ x[0] }}")
                    html.Td("{{ x[1] }}")
    with _dialog("log", "What the models have written", 860):
        html.Pre("{{ log || 'Nothing yet.' }}", classes="code scroll", raw_attrs=['tabindex="0"'])  # fmt: skip
    with _dialog("delete", "Delete this run?", 480):
        html.P("{{ doomed?.title }}, {{ doomed?.when }}. Its results cannot be brought back.")  # fmt: skip
        with html.Div(classes="buttons"):
            button("Keep it", "dialog = ''")
            with html.Button(type="button", classes="b stop", click=(app.delete_run, "[doomed.name]")):  # fmt: skip
                html.Span("Delete", click="dialog = ''")
    with _dialog("quit", "End Shop Floor?", 480):
        html.P("Closing the tab leaves the program running. This ends it, together with a run that has not finished. Finished runs are kept.")  # fmt: skip
        with html.Div(classes="buttons"):
            button("Go on", "dialog = ''")
            button("End", app.quit, "", "stop")
    with _dialog("help", "Help"), html.Div(classes="scroll text"):
        for title, text in HELP:
            html.H3(title)
            html.P(text)


HELP = (
    ("How it works", "Left is the recipe: steps from top to bottom. Run carries them out. Steps that did not change since the last run are not calculated again. Middle and right show the result."),
    ("Settings", "Every step shows the settings that matter most. The rest is under Advanced. 'changed' marks what differs from the standard value; point at it to see that value. Numbers may be typed as 2e6. Undo takes back the last change."),
    ("Spin and grain", "In the laser models a spin is an orientation: its place in a list of crystal orientations. It is not a grain number, because grains far apart can have the same spin. Spin 0 means liquid. The field 'grain' of the other models holds grain numbers."),
    ("Looking at the block", "Drag to turn, scroll to come closer, drag with Shift to move. The buttons at the edge do the same. The sliders below cut the block along x, y and z."),
    ("Where things are kept", "Every run has a folder with its recipe, script, log and results. The terminal says where. Use Script to go on in Python, and ParaView for other pictures."),
    ("Keys", "Tab goes from one control to the next, Enter or Space presses it, Escape closes a window, Ctrl+Enter runs the recipe."),
)  # fmt: skip
