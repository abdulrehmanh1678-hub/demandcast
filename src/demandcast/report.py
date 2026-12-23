"""The owner's report: one HTML file with the answer first and the workings below it."""

from functools import partial
from html import escape

from .charts import forecast_chart, methods_chart, replay_chart, week_table
from .engine import Forecast, ProductForecasts
from .narrative import amount, cleaning, day_text, methods_caption, percent, period_text, summarize
from .orders import Orders

STYLE = """
:root{color-scheme:light;--page:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--past:#257de0;--ahead:#f47230;--rest:#c2c2c2;--edge:rgba(11,11,11,.1)}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;
--grid:#303030;--axis:#474747;--past:#338ced;--ahead:#e76624;--rest:#474747;--edge:rgba(255,255,255,.1)}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:940px;margin:0 auto;padding:40px 20px 64px}
h1{font-size:clamp(1.5rem,1.1rem + 1.8vw,2.1rem);line-height:1.25;margin:0 0 10px;text-wrap:balance;max-width:24em}
h2{font-size:1.1rem;margin:0 0 4px}
p{margin:0 0 10px;max-width:68ch}
.kicker,.soft,figcaption{color:var(--soft)}
.kicker{margin:0 0 8px;font-size:.9rem}
.lead{font-size:1.1rem}
section{background:var(--card);border:1px solid var(--edge);border-radius:12px;padding:22px 24px;margin-top:20px}
ul{margin:6px 0 0;padding-left:1.15em}li{margin:4px 0;max-width:68ch}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:20px}
.two section{margin-top:0}.two{margin-top:20px}
.plot{overflow-x:auto;margin:14px 0 0;position:relative}
svg{display:block;width:100%;min-width:620px;height:auto;overflow:visible}
svg text{fill:var(--soft);font-size:12.5px;font-variant-numeric:tabular-nums}
svg text.strong{fill:var(--ink);font-weight:600}
svg:focus-visible{outline:2px solid var(--past);outline-offset:4px;border-radius:4px}
.grid{stroke:var(--grid)}.axis{stroke:var(--axis)}
.line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.line.past{stroke:var(--past)}.line.ahead{stroke:var(--ahead)}
.band{fill:var(--ahead);opacity:.16}
.dot{stroke:var(--card);stroke-width:2;fill:var(--past)}
.bar.past{fill:var(--past)}.bar.rest{fill:var(--rest)}
.cross{stroke:var(--soft);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:.88rem;color:var(--soft);margin-top:10px}
.key{display:inline-block;width:16px;height:2px;margin-right:7px;vertical-align:middle;border-radius:1px}
.key.past{background:var(--past)}.key.ahead{background:var(--ahead)}
.key.band{background:var(--ahead);opacity:.28;height:10px;border-radius:3px}
.key.dot{width:10px;height:10px;border-radius:50%}
.tip{position:fixed;z-index:2;pointer-events:none;background:var(--card);border:1px solid var(--edge);border-radius:8px;
padding:8px 11px;font-size:.85rem;box-shadow:0 4px 16px rgba(0,0,0,.14);white-space:nowrap}
.tip b{font-variant-numeric:tabular-nums}.tip div{color:var(--soft)}.tip div b{color:var(--ink)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:.94rem;font-variant-numeric:tabular-nums}
th{font-weight:600;color:var(--soft);font-size:.85rem}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid var(--grid)}
th:first-child,td:first-child{text-align:left;padding-left:0}
tr:last-child td{border-bottom:0}
details{margin-top:14px}summary{cursor:pointer;color:var(--soft);font-size:.92rem}
footer{color:var(--soft);font-size:.88rem;margin-top:26px}
@media print{body{background:#fff}section{break-inside:avoid}}
"""

SCRIPT = """
const first=document.querySelector('.plot');first.scrollLeft=first.scrollWidth;
const tip=document.createElement('div');tip.className='tip';tip.hidden=true;document.body.append(tip);
for(const svg of document.querySelectorAll('svg[data-hover]')){
 const points=JSON.parse(svg.dataset.hover),width=svg.viewBox.baseVal.width,height=svg.viewBox.baseVal.height;
 const cross=document.createElementNS('http://www.w3.org/2000/svg','line');
 cross.setAttribute('class','cross');cross.setAttribute('y1',14);cross.setAttribute('y2',height-30);
 cross.style.display='none';svg.append(cross);let at=points.length-1;
 const show=i=>{at=Math.max(0,Math.min(points.length-1,i));const p=points[at],box=svg.getBoundingClientRect();
  cross.setAttribute('x1',p.x);cross.setAttribute('x2',p.x);cross.style.display='';
  tip.replaceChildren();const head=document.createElement('div');head.textContent=p.t;tip.append(head);
  for(const [kind,name,value] of p.r){const row=document.createElement('div'),key=document.createElement('span'),
   strong=document.createElement('b');key.className='key '+kind;strong.textContent=value;
   row.append(key,strong,' '+name);tip.append(row)}
  tip.hidden=false;const x=box.left+p.x/width*box.width,w=tip.offsetWidth;
  tip.style.left=Math.max(8,Math.min(innerWidth-w-8,x+(x>innerWidth/2?-w-12:12)))+'px';tip.style.top=(box.top+24)+'px'};
 const hide=()=>{tip.hidden=true;cross.style.display='none'};
 svg.addEventListener('pointermove',e=>{const box=svg.getBoundingClientRect(),x=(e.clientX-box.left)/box.width*width;
  let best=0;points.forEach((p,i)=>{if(Math.abs(p.x-x)<Math.abs(points[best].x-x))best=i});show(best)});
 svg.addEventListener('pointerleave',hide);svg.addEventListener('blur',hide);
 svg.addEventListener('focus',()=>{if(svg.matches(':focus-visible'))show(at)});
 svg.addEventListener('keydown',e=>{const step={ArrowLeft:-1,ArrowRight:1}[e.key];
  if(step){e.preventDefault();show(at+step)}else if(e.key==='Escape')hide()});
}
"""


def _list(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>" if items else ""


def _legend(*keys: tuple[str, str]) -> str:
    spans = "".join(f'<span><span class="key {kind}"></span>{escape(name)}</span>' for kind, name in keys)
    return f'<div class="legend">{spans}</div>'


def _table(head: list[str], rows: list[list[str]]) -> str:
    top = "".join(f"<th>{escape(cell)}</th>" for cell in head)
    body = "".join("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table></div>'


def render_report(
    result: Forecast,
    orders: Orders | None = None,
    products: ProductForecasts | None = None,
    title: str = "Sales forecast",
    currency: str = "",
) -> str:
    """The report as one HTML page. It loads nothing from the network."""
    words = summarize(result, currency)
    measure, unit = result.sales.measure, result.sales.frequency.unit
    say = partial(amount, measure=measure, currency=currency, exact=True)
    history = result.sales.values.index
    first = history[0] - (history[1] - history[0]) + (history[1] - history[0]) / result.sales.frequency.days

    weeks = [
        [f"{day_text(row['from'])} to {day_text(row['to'])}", say(row["forecast"])]
        for _, row in week_table(result).iterrows()
    ]
    every = [
        [f"{day:%a} {day_text(day, True)}", say(row.forecast), f"{say(row.low)} to {say(row.high)}"]
        for day, row in result.table.iterrows()
    ]
    parts = [
        f'<p class="kicker">{escape(title)}, from orders between {day_text(first, True)} '
        f"and {day_text(history[-1], True)}</p>",
        f"<h1>{escape(words.headline)}</h1>",
        f'<p class="lead">{escape(words.likely)}</p>',
        _list(words.compared),
        "<section><h2>What's coming</h2>",
        f'<p class="soft">{measure.capitalize()} by {unit}</p>',
        f'<div class="plot">{forecast_chart(result, currency)}</div>',
        _legend(
            ("past", "Sales so far"),
            ("ahead", "Forecast"),
            ("band", f"Likely range, {percent(result.level)} of {unit}s"),
        ),
        _list(words.ahead),
        f"<details><summary>Every {unit} as a table</summary>",
        _table(["Date" if unit == "day" else "Week to", "Forecast", "Likely range"], every),
        "</details></section>",
        '<div class="two"><section><h2>How far to trust it</h2>',
        "".join(f"<p>{escape(line)}</p>" for line in words.trust),
        "</section><section><h2>Week by week</h2>",
        _table(["Days", "Forecast"], weeks),
        "</section></div>",
    ]
    if words.cautions:
        parts += ["<section><h2>What it can't know</h2>", _list(words.cautions), "</section>"]
    if products and (products.done or products.skipped):
        parts.append(_products_section(products, currency))
    if result.check:
        rows = [
            [day_text(result.tests.dates[fold][0], True), say(actual), say(forecast), f"{say(low)} to {say(high)}"]
            for fold, actual, forecast, low, high in zip(
                result.check.folds,
                result.check.actual.sum(axis=1),
                result.check.forecast.sum(axis=1),
                result.check.total_low,
                result.check.total_high,
                strict=True,
            )
        ]
        parts += [
            "<section><h2>What it would have said before</h2>",
            f'<p class="soft">Total over {result.horizon} {unit}s from each date, forecast without seeing them</p>',
            f'<div class="plot">{replay_chart(result, currency)}</div>',
            _legend(("past dot", "What happened"), ("ahead", "Forecast"), ("band", "Likely range")),
            "<details><summary>As a table</summary>",
            _table(["From", "What happened", "Forecast", "Likely range"], rows),
            "</details></section>",
        ]
    parts += [
        "<section><h2>The methods that were tried</h2>",
        f"<p>{escape(words.method)}</p>",
        f'<p class="soft">{escape(methods_caption(result))}</p>',
        f'<div class="plot">{methods_chart(result)}</div></section>',
    ]
    if orders:
        lines = cleaning(orders.rows_read, orders.rows_used, orders.issues)
        parts += ["<section><h2>What was done to the file</h2>", _list(lines), "</section>"]
    parts.append(f"<footer>Made with demandcast. Covers {escape(period_text(result))}.</footer>")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{STYLE}</style></head><body><main>{''.join(parts)}</main>"
        f"<script>{SCRIPT}</script></body></html>"
    )


def _products_section(products: ProductForecasts, currency: str) -> str:
    rows = []
    for name, item in products.done.items():
        say = partial(amount, measure=item.sales.measure, currency=currency, exact=True)
        spacing, before = item.sales.frequency, item.sales.values.to_numpy()[-item.horizon :].sum()
        off = percent(item.check.total_error) if item.check else "not tested"
        rows.append([
            name, f"{item.horizon} {spacing.unit}s", say(before), say(item.total),
            f"{say(item.total_low)} to {say(item.total_high)}", off,
        ])  # fmt: skip
    out = "<section><h2>Best-selling products</h2>"
    if rows:
        measure = next(iter(products.done.values())).sales.measure
        out += f'<p class="soft">{measure.capitalize()}, each product forecast on its own</p>'
        out += _table(["Product", "Ahead", "Period before", "Forecast", "Likely range", "Usually off by"], rows)
    out += _list([f"{name}: {why}" for name, why in products.skipped.items()])
    return out + "</section>"
