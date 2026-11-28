# Data preparation

The clavien-dindo score shows the worst state at any point, it can be caused in the middle of the process, not necessarily from the beginning - data augmentation: clipping documents from start to certain point cant simply use the final/worst score. - use LLMs to create score after each document?

# Patient App – My Suggestions (NiceGUI)

Hi, here's what I suggest for the patient dashboard. It's ordered roughly by priority. Every feature fits in **NiceGUI**, so we don't need a separate frontend.

---

## 0. Stack and networking

- **Framework:** NiceGUI (Python, Vue/Quasar under the hood). Charts with `ui.echart`, tooltips with `.tooltip()`.
- **Bind to all interfaces** so colleagues on the network can reach it:

```python
ui.run(host='0.0.0.0', port=8080, storage_secret='CHANGE_ME')
```

> [!IMPORTANT]
> **Open the port range in the firewall.** I suggest reserving **8080–8090** (one port per instance or dev). Change it if IT gives us a different range.

```powershell
# Windows (admin)
New-NetFirewallRule -DisplayName "NiceGUI 8080-8090" -Direction Inbound -Protocol TCP -LocalPort 8080-8090 -Action Allow
```
```bash
# Linux
sudo ufw allow 8080:8090/tcp
```

---

## 1. Pilot walkthrough on first startup

- Run a guided tour **only on the first visit**, using a flag in `app.storage.user['tour_done']`.
- Each step **highlights one element**: dim the background, give the active element an accent outline, and show a tooltip that explains it.
- It must be **responsive**: the steps have to work on a tablet at the bedside too.
- The tour can be **restarted** with a "?" button in the header.
- Library: [driver.js](https://driverjs.com/), loaded via `ui.add_head_html`. Bundle it locally if the hospital network blocks CDNs.

```python
if not app.storage.user.get('tour_done'):
    ui.run_javascript('startTour()')   # driver.js steps defined in head html
    app.storage.user['tour_done'] = True
```

- Use **tooltips everywhere** after the tour too: `ui.button('Predict').tooltip('Estimates outcome if parts of the operation are removed')`.

---

## 2. Text → highlight what matters

- Show the original clinical text (report or discharge note) **unchanged**.
- Highlight the important parts **in place** with `<mark>` and a colour per category:
  - 🔴 complications / critical findings
  - 🟠 diagnoses
  - 🔵 medications / dosages
  - 🟢 procedures
- Hovering a highlight shows a tooltip with the reason (e.g. "flagged: post-op bleeding").
- Start with a **keyword/rule list** and move to NER or an LLM later if needed.

---

## 3. Application → graph: better vs. worse

- A line chart of the patient's condition score over time, with a **green zone (better)** and a **red zone (worse)** as background bands (ECharts `markArea`).
- A trend arrow ↑/↓ next to the latest value.

---

## 4. Prediction before the final report

- Show a predicted Clavien–Dindo grade only while the final report is missing. Use the notes available at that point in the patient timeline.
- Create incomplete examples from completed cases by cutting the timeline at realistic points before the final report. Keep the final recorded grade as the training and evaluation label.

---

## 5. Dependency graph on another variable

- A scatter or line chart: outcome vs. a selectable variable (age, BMI, lab value, operation length…).
- The X-axis variable is picked from a dropdown, so it's one chart instead of many.

---

## 6. Patient's history so far

- **Total time spent on examinations so far** shown as a KPI card (e.g. "14 h 30 min across 9 examinations").
- A **bar chart of document types**: which papers the patient has the most of (lab results, imaging, consults, discharge notes…), sorted descending.

---

## 7. Day 0 = operation (key point)

- The **whole timeline is relative to the operation**: D-7 … **D0** … D+30.
- D0 is a **bold vertical line** with a label, in every time chart (ECharts `markLine`).

```python
'markLine': {'data': [{'xAxis': 0, 'label': {'formatter': 'D0 – Operation'}}],
             'lineStyle': {'width': 3, 'color': '#d32f2f'}}
```

---

## 8. Highlight complications during the operation

- Complications show up as **red markers/icons** on the D0 timeline. Hover shows the type, time and severity.
- They're also **listed at the top** of the operation detail, never hidden in the text.

---

## 9. Patient "aura" by state

- The patient card gets a **coloured glow** that matches the current state:
  - 🟢 stable 🟡 watch 🔴 critical (slow pulse animation only for critical)
- Plain CSS `box-shadow` with a class per state.

> [!NOTE]
> Never use colour alone (colour-blind users). Also show a text label or icon.

---

## 10. User can change the problem level

- A severity selector (e.g. 1–5 or Low/Medium/High) on the patient card.
- Changing it **updates the aura immediately**.
- Store **who changed it, when, and from/to what** (audit log). That's mandatory for medical data.

---

## 11. Tester skill for the GUI

- An agent skill (`SKILL.md`) that runs automated GUI tests with NiceGUI's built-in testing.
- `User` fixture: fast, no browser. `Screen` fixture: real browser via Selenium, for the tour and charts.

```python
# conftest.py
pytest_plugins = ['nicegui.testing.user_plugin']

# test_app.py
async def test_day0_visible(user):
    await user.open('/patient/1')
    await user.should_see('D0 – Operation')
```

- The skill covers: first-start tour appears once, highlights render, D0 marker exists, the aura changes when severity changes, and the prediction appears only when the final report is missing.

---

### Suggested build order
1. Day 0 timeline + complications (7, 8)
2. Patient history KPIs + doc bar chart (6)
3. Aura + severity change (9, 10)
4. Text highlighting (2)
5. Better/worse + dependency graphs (3, 5)
6. Walkthrough + tooltips (1)
7. Prediction (4). This needs a validated model first.
8. Tester skill (11), written alongside each step
