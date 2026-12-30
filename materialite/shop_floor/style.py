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

"""How the page looks. In Python, so that it is always installed with the package."""

STYLE = """
/* Light, plain, and the same on every machine. Text on its ground has a contrast of at least 4.5. */
:root { --ink: #1b1d20; --quiet: #565b61; --line: #d5d9dd; --ground: #f4f5f6; --blue: #1b62b8; --bad: #b3261e; --care: #8a5300; --good: #1c6b3c; }
html { overflow: hidden !important; }
.page { position: fixed; inset: 0; display: flex; flex-direction: column; color: var(--ink); background: white; font: 14px/1.4 "Segoe UI", Roboto, system-ui, sans-serif; }
.page *, .dialog * { box-sizing: border-box; }
.page h1 { font-size: 24px; font-weight: 600; }
.page h2, .dialog h2 { font-size: 15px; font-weight: 600; }
.page h3, .dialog h3 { font-size: 13px; font-weight: 600; margin: 0; }
.page h4 { font-size: 12px; font-weight: 600; color: var(--quiet); margin: 10px 0 2px; }
.page p, .dialog p { margin: 0 0 8px; }
.quiet { color: var(--quiet); font-size: 12px; }
.grow { flex: 1; }
.scroll { overflow: auto; flex: 1; min-height: 0; scrollbar-width: thin; }
.head { display: flex; align-items: center; gap: 8px; min-height: 36px; }
.bad { color: var(--bad) !important; } .care { color: var(--care) !important; } .good { color: var(--good) !important; } .plain { color: var(--quiet) !important; }

/* controls */
.page input[type=text], .page select, .dialog input[type=text] { border: 1px solid #8b9198; border-radius: 4px; background: white; color: var(--ink); height: 28px; padding: 0 6px; font: inherit; min-width: 0; }
.page select { padding: 0 2px; appearance: auto; }
.page input[type=checkbox] { width: 16px; height: 16px; accent-color: var(--blue); }
.page :focus-visible, .dialog :focus-visible { outline: 2px solid var(--blue); outline-offset: 1px; }
.b { display: inline-flex; align-items: center; gap: 6px; height: 30px; padding: 0 11px; border: 1px solid #a9afb5; border-radius: 5px; background: white; cursor: pointer; white-space: nowrap; }
.b:hover:not(:disabled), .tool:hover:not(:disabled) { background: #e8eef6; }
.b:disabled, .tool:disabled { opacity: .45; cursor: default; }
.b.flat { border-color: transparent; background: transparent; padding: 0 7px; }
.b.small { height: 24px; font-size: 12px; padding: 0 8px; }
.b.main { background: var(--blue); border-color: var(--blue); color: white; font-weight: 600; }
.b.main:hover:not(:disabled) { background: #154e94; }
.b.stop { background: var(--bad); border-color: var(--bad); color: white; font-weight: 600; }
.b.stop:hover { background: #8f1d17 !important; }
.b.wide { width: 100%; justify-content: center; border-style: dashed; margin: 4px 0 12px; }
.tool { display: inline-flex; align-items: center; justify-content: center; width: 28px; height: 28px; border-radius: 5px; border: 0; background: transparent; cursor: pointer; flex: none; }
.tag { font-size: 11px; line-height: 18px; padding: 0 7px; border-radius: 9px; background: #fbe6c8; color: #6b4000; white-space: nowrap; }
.tag.plain { background: #e9ecef; }
.tag.missing { background: #f9dedc; color: var(--bad); }

/* frame */
.top { display: flex; align-items: center; gap: 2px; height: 46px; padding: 0 10px; border-bottom: 1px solid var(--line); flex: none; }
.brand { display: flex; align-items: center; gap: 7px; font-weight: 600; font-size: 16px; margin-right: 12px; color: var(--blue); background: none; border: 0; cursor: pointer; }
.top .title { width: 230px; border-color: transparent; font-weight: 600; margin-right: 6px; }
.top .title:hover, .top .title:focus { border-color: #8b9198; }
.machine { display: flex; align-items: center; gap: 5px; font-size: 12px; color: var(--quiet); margin: 0 12px; white-space: nowrap; }
.columns { display: flex; flex: 1; min-height: 0; }
.left { width: 356px; flex: none; display: flex; flex-direction: column; border-right: 1px solid var(--line); background: var(--ground); }
.left > .head, .left > .scroll { padding: 0 10px; }
.middle { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.right { width: 304px; flex: none; display: flex; flex-direction: column; border-left: 1px solid var(--line); }
.right > .scroll { padding: 0 12px 12px; }
.bottom { display: flex; align-items: center; gap: 12px; height: 34px; padding: 0 10px; border-top: 1px solid var(--line); flex: none; font-size: 13px; }
.verdict { display: flex; align-items: center; gap: 6px; background: none; border: 0; cursor: pointer; font-weight: 600; }
.verdict:disabled { cursor: default; }
.said { color: var(--quiet); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* steps */
.step { background: white; border: 1px solid var(--line); border-radius: 6px; margin-bottom: 6px; }
.step.error { border-color: var(--bad); }
.step.open { box-shadow: 0 1px 5px rgba(0,0,0,.14); }
.bar { display: flex; align-items: center; gap: 8px; width: 100%; padding: 6px 8px; text-align: left; background: none; border: 0; cursor: pointer; }
.count { width: 24px; height: 24px; border-radius: 12px; background: #e3e7eb; display: flex; align-items: center; justify-content: center; font-weight: 600; font-size: 12px; flex: none; }
.count.done, .count.kept { background: #d3ecdc; color: var(--good); } .count.failed { background: #f9dedc; color: var(--bad); }
.names { flex: 1; min-width: 0; display: flex; flex-direction: column; text-align: left; }
.name { font-weight: 600; } .name, .brief { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.brief { font-size: 12px; color: var(--quiet); }
.form { padding: 0 10px 8px; }
.purpose { font-size: 12.5px; color: var(--quiet); } .purpose.note { color: var(--ink); }
.row { padding: 3px 0; display: flex; flex-wrap: wrap; align-items: center; column-gap: 8px; }
.row .label { flex: 1; min-width: 120px; font-size: 13px; line-height: 1.25; cursor: help; }
.dot { display: inline-block; font-size: 10.5px; color: var(--blue); margin-left: 6px; }
.field { display: flex; align-items: center; gap: 5px; flex: none; }
.field input[type=text] { width: 86px; text-align: right; }
.row.text .field input { text-align: left; width: 130px; }
.field select { width: 168px; }
.unit { width: 50px; font-size: 12px; color: var(--quiet); white-space: nowrap; }
.row.switch .field { width: 141px; } .row.integer .field, .row.number .field { width: 141px; }
.three { display: flex; gap: 4px; } .three input[type=text] { width: 50px; text-align: right; }
.row.file .label, .row.item .label { flex-basis: 100%; }
.row.file .field, .row.item .field, .row.file .file { width: 100%; display: flex; gap: 6px; } .row.file .file input { flex: 1; text-align: left; } .row.item .field > span { flex: 1; } .row.item select { width: 100%; }
.help, .message { flex-basis: 100%; font-size: 12px; color: var(--quiet); padding: 1px 0 3px; }
.help.focus { display: none; } .row:focus-within .help.focus { display: block; }
.row.error input, .row.error select { border-color: var(--bad) !important; border-width: 2px !important; }
.row.error .message { color: var(--bad); } .row.warning .message { color: var(--care); }
.check { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; cursor: pointer; }
details { border-top: 1px solid var(--line); margin-top: 6px; padding-top: 5px; }
summary { cursor: pointer; font-size: 13px; padding: 2px 0; }
.tools { display: flex; align-items: center; margin-top: 6px; border-top: 1px solid var(--line); padding-top: 4px; }
.makes { flex: 1; text-align: right; font-size: 12px; color: var(--quiet); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.problem { display: flex; gap: 7px; padding: 6px 8px; border-radius: 5px; margin: 5px 0; font-size: 13px; line-height: 1.35; background: #eef2f6; overflow-wrap: anywhere; }
.problem.error { background: #fbeae9; color: #7d1a14; } .problem.warning { background: #fdf1df; color: #5f3900; }
.fixes { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 5px; }

/* picture */
.middle > .head { padding: 4px 8px; gap: 10px; border-bottom: 1px solid var(--line); }
.middle > .head { overflow: hidden; } .middle > .head label, .middle > .head > span:not(.grow) { display: flex; align-items: center; gap: 5px; min-width: 0; font-size: 13px; white-space: nowrap; }
.middle > .head select { max-width: 175px; flex: 0 1 auto; min-width: 60px; } .middle > .head .grow { flex: 1 1 0; } .middle > .head .b { flex: none; }
.picture { position: relative; flex: 1; min-height: 0; background: #f4f5f6; }
.nothing { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px; color: var(--quiet); background: #f4f5f6; }
.notice { position: absolute; left: 80px; bottom: 34px; background: #fdf1df; color: #5f3900; border-radius: 5px; padding: 4px 10px; font-size: 12.5px; }
.notice.higher { bottom: 40px; }
.which { position: absolute; bottom: 6px; max-width: calc(50% - 80px); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; background: rgba(255,255,255,.85); border-radius: 4px; padding: 2px 8px; font-size: 12px; }
.divide { position: absolute; left: 50%; top: 0; bottom: 0; border-left: 1px solid #a9afb5; pointer-events: none; }
.which.first { left: 70px; } .which.second { left: calc(50% + 70px); }
.camera { position: absolute; right: 8px; top: 8px; display: flex; flex-direction: column; background: rgba(255,255,255,.9); border: 1px solid var(--line); border-radius: 6px; font-weight: 600; }
.ipf { position: absolute; left: 8px; top: 8px; width: 122px; text-align: center; background: rgba(255,255,255,.88); border-radius: 6px; padding: 16px 12px 4px; }
.triangle { position: relative; margin-bottom: 14px; } .triangle img { width: 88px; display: block; margin: 0 auto; }
.triangle span { position: absolute; font-size: 10.5px; line-height: 13px; transform: translateX(-50%); }
.under { border-top: 1px solid var(--line); padding: 5px 10px; font-size: 12.5px; }
.key { display: flex; flex-wrap: wrap; align-items: center; gap: 3px 8px; min-height: 26px; } .full { flex-basis: 100%; }
.gradient { flex: 1; min-width: 80px; height: 14px; border: 1px solid #8b9198; }
.page input.end { width: 66px; height: 24px; text-align: right; font-size: 12px; }
.chip { display: inline-flex; align-items: center; gap: 4px; margin-right: 6px; } .chip i { width: 13px; height: 13px; border: 1px solid #777; }
.cuts { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-top: 2px; } .cut { display: flex; align-items: center; gap: 2px; flex: 1; min-width: 60px; max-width: 150px; }

/* result */
.state { display: flex; gap: 7px; align-items: flex-start; margin-bottom: 8px; } .state.done { color: var(--good); } .state.failed, .state.crashed { color: var(--bad); }
.right .chart, .right .texture, .right .differences, .head ~ .runs { border-top: 1px solid var(--line); padding-top: 8px; margin-top: 8px; }
.chart .dot { opacity: 0; margin: 0; } .dot:hover, .chart .dot:hover { opacity: .45; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 12px; } .legend i { display: inline-block; width: 22px; vertical-align: middle; margin-right: 5px; }
.poles { display: flex; gap: 8px; margin: 6px 0; text-align: center; font-size: 12px; } .poles > div { flex: 1; min-width: 0; } .poles img { width: 100%; display: block; }
.scale { display: flex; gap: 8px; align-items: center; font-size: 12px; } .scale i { flex: 1; height: 8px; background: linear-gradient(to right, #440154, #3b528b, #21918c, #5ec962, #fde725); } .texture p { font-size: 12px; margin: 6px 0 0; }
.numbers { width: 100%; border-collapse: collapse; font-size: 13px; } .numbers td { padding: 3px 0; border-bottom: 1px solid #eceef0; } .numbers td:last-child { text-align: right; font-weight: 600; white-space: nowrap; }
.run { display: flex; align-items: center; border-radius: 5px; padding: 3px 0 3px 6px; } .run.now { background: #e8eef6; box-shadow: inset 3px 0 var(--blue); } .run .names { background: none; border: 0; cursor: pointer; }
.differences ul { margin: 4px 0 0 18px; font-size: 12.5px; }
pre { font: 12px/1.45 Consolas, "Roboto Mono", monospace; white-space: pre-wrap; overflow-wrap: anywhere; } details pre { max-height: 220px; overflow: auto; }

/* first page */
.start { position: absolute; inset: 46px 0 0 0; background: var(--ground); overflow: auto; z-index: 5; } .inner { max-width: 1080px; margin: 0 auto; padding: 22px 20px; } .inner h2 { margin: 16px 0 6px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(235px, 1fr)); gap: 12px; margin: 14px 0; } .cards.small { gap: 8px; margin: 6px 0 14px; }
.card { display: flex; flex-direction: column; gap: 6px; text-align: left; background: white; border: 1px solid #b9bfc5; border-radius: 8px; padding: 12px; cursor: pointer; font-size: 13px; }
.card:hover { border-color: var(--blue); box-shadow: 0 1px 6px rgba(0,0,0,.16); } .card-head { display: flex; align-items: center; gap: 8px; font-size: 14px; color: var(--ink); }
.card .v-icon { color: var(--blue); } .tags { display: flex; gap: 5px; margin-top: auto; } .others, .earlier { display: flex; flex-wrap: wrap; gap: 8px; }

/* windows on top */
.dialog { background: white; color: var(--ink); border-radius: 8px; padding: 8px 16px 14px; display: flex; flex-direction: column; max-height: 84vh; font: 14px/1.4 "Segoe UI", Roboto, system-ui, sans-serif; }
.code { background: var(--ground); border: 1px solid var(--line); border-radius: 5px; padding: 8px 10px; min-height: 120px; }
.buttons { display: flex; justify-content: flex-end; gap: 8px; margin-top: 12px; } .path { flex: 1; }
.entries { flex: none; height: 46vh; border: 1px solid var(--line); border-radius: 5px; margin-top: 6px; } .entries button { display: flex; align-items: center; gap: 7px; width: 100%; padding: 4px 9px; text-align: left; background: none; border: 0; cursor: pointer; } .entries button:hover { background: #e8eef6; }
.tables { display: flex; gap: 24px; } .tables .numbers { max-width: 320px; } .numbers th { text-align: left; font-size: 12px; } .numbers th:last-child { text-align: right; }
.text h3 { margin-top: 10px; }
"""
