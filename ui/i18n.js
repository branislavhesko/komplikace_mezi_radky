(() => {
    const CS_TO_EN = {
        "Komplikace mezi řádky": "Complications Between the Lines",
        "FN Brno · Fakultní nemocnice Brno": "FN Brno · University Hospital Brno",
        "Pacient nenačten": "No patient loaded",
        "Průvodce": "Guide",
        "Nastavení": "Settings",
        "Světlý režim": "Light mode",
        "Přepne aplikaci z tmavého do světlého vzhledu.": "Switch the app between dark and light theme.",
        "Jazyk / Language": "Language / Jazyk",
        "Přepne rozhraní mezi češtinou (CZ) a angličtinou (EN).": "Switch interface between Czech (CZ) and English (EN).",
        "Zavřít": "Close",
        "Postup": "Workflow",
        "Kliknutím na položku přepnete stránku.": "Click an item to switch view.",
        "Výběr pacienta": "Select patient",
        "1. Výběr pacienta": "1. Select patient",
        "Vyberte pacienta ze seznamu nebo nahrajte XML níže.": "Select a patient from the list or upload XML below.",
        "Zprávy & Predikce": "Reports & Predictions",
        "Uložit změny": "Save changes",
        "Uložit změny?": "Save changes?",
        "Odejít bez uložení": "Leave without saving",
        "Zůstat zde": "Stay here",
        "Ano, uložit": "Yes, save",
        "Analýza": "Analytics",
        "Srovnání metod": "Method comparison",
        "Seznam pacientů": "Patient list",
        "Srovnání metod (CDC)": "Method comparison (CDC)",
        "Srovnání metod a postupů (CDC)": "Method & procedure comparison (CDC)",
        "Pacient": "Patient",
        "Klikněte na řádek": "Click a row",
        "Poslední zpráva": "Latest report",
        "Poslední uložení": "Last saved",
        "Ruční načtení (XML)": "Manual load (XML)",
        "Načíst XML": "Load XML",
        "Spojeno": "Connected",
        "Přerušeno": "Disconnected",
        "Server": "Server",
        "AI model": "AI model",
        "Ověřuji…": "Checking…",
        "Celkem případů": "Total cases",
        "celý dataset": "full dataset",
        "Bez komplikací (0)": "No complications (0)",
        "Bez komp. (0)": "No comp. (0)",
        "Jakákoliv (≥ I)": "Any (≥ I)",
        "Jakákoliv komplikace (≥ I)": "Any complication (≥ I)",
        "Závažné (≥ IIIa)": "Severe (≥ IIIa)",
        "Stupeň IIIb": "Grade IIIb",
        "Srovnat podle": "Compare by",
        "Sledovaná metrika": "Target metric",
        "Filtr: Typ operace": "Filter: Procedure",
        "Filtr: Diagnóza": "Filter: Diagnosis",
        "Filtr: Pankreas": "Filter: Pancreas",
        "Všechny": "All",
        "Metoda A": "Method A",
        "Metoda B": "Method B",
        "Nástroj transekce pankreatu": "Pancreas transection tool",
        "Typ operace": "Procedure type",
        "Rekonstrukce (anastomóza)": "Reconstruction (anastomosis)",
        "Operační přístup (řez)": "Surgical approach (incision)",
        "Drenáž": "Drainage",
        "Charakter pankreatu": "Pancreas texture",
        "Diagnóza (MKN-10)": "Diagnosis (ICD-10)",
        "Rozložení stupňů Clavien–Dindo podle skupiny (%)": "Clavien–Dindo grade distribution by group (%)",
        "Přehled podle skupin": "Breakdown by group",
        "Pro přímé srovnání jsou potřeba alespoň dvě skupiny v aktuálním filtru.": "At least two groups in the current filter are required for comparison.",
        "Žádné případy nevyhovují zvolenému filtru.": "No cases match the selected filter.",
        "Interaktivní průvodce aplikací": "Interactive app walkthrough",
        "Ukázková data (dva syntetické případy)": "Demo data (two synthetic cases)",
        "Spustit ukázku": "Start demo",
        "Vlastní / reálná data": "Own / real data",
        "Spustit na datech": "Start on data",
        "Ukončit": "Exit",
        "Zpět": "Back",
        "Další": "Next",
        "Dokončit": "Finish",
        "Hotovo": "Done",
        "Povinné": "Required",
        "Volitelné": "Optional",
        "Predikce komplikace": "Complication prediction",
        "Ruční změna klasifikace": "Manual grade override",
        "Časová osa": "Timeline",
        "Legenda": "Legend",
        "Reálná data": "Real data",
    };

    const PREFIX_MAP = [
        ["Zdroj extrakce:", "Extraction source:"],
        ["hodnocení Clavien–Dindo", "Clavien–Dindo grading"],
        ["Krok ", "Step "],
    ];

    let currentLang = localStorage.getItem("fnb-lang") === "en" ? "en" : "cs";
    let observer = null;

    function translateText(csText, lang) {
        if (lang !== "en") return csText;
        const trimmed = csText.trim();
        if (!trimmed) return csText;
        if (CS_TO_EN[trimmed]) {
            return csText.replace(trimmed, CS_TO_EN[trimmed]);
        }
        let out = csText;
        for (const [cs, en] of PREFIX_MAP) {
            if (out.includes(cs)) out = out.split(cs).join(en);
        }
        return out;
    }

    function shouldSkip(node) {
        const el = node.parentElement;
        if (!el) return true;
        if (el.closest(".document-scroll, script, style, code, pre")) return true;
        if (el.classList.contains("q-icon") || el.classList.contains("material-icons")) return true;
        return false;
    }

    function applyToSubtree(root, lang) {
        if (!root) return;
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) {
            if (shouldSkip(node)) continue;
            const val = node.nodeValue || "";
            if (!val.trim()) continue;
            if (node.__fnbCs === undefined) {
                node.__fnbCs = val;
            } else if (lang === "en" && val !== translateText(node.__fnbCs, "en") && val !== node.__fnbCs) {
                node.__fnbCs = val;
            }
            const next = translateText(node.__fnbCs, lang);
            if (node.nodeValue !== next) node.nodeValue = next;
        }
    }

    function startObserver() {
        if (observer || !document.body) return;
        observer = new MutationObserver((mutations) => {
            if (currentLang !== "en") return;
            for (const m of mutations) {
                for (const added of m.addedNodes) {
                    if (added.nodeType === Node.ELEMENT_NODE) {
                        applyToSubtree(added, currentLang);
                    } else if (added.nodeType === Node.TEXT_NODE && !shouldSkip(added)) {
                        added.__fnbCs = added.nodeValue || "";
                        const next = translateText(added.__fnbCs, currentLang);
                        if (added.nodeValue !== next) added.nodeValue = next;
                    }
                }
            }
        });
        observer.observe(document.body, { childList: true, subtree: true });
    }

    globalThis.setFnbLang = (lang) => {
        currentLang = lang === "en" ? "en" : "cs";
        localStorage.setItem("fnb-lang", currentLang);
        document.documentElement.lang = currentLang;
        applyToSubtree(document.body, currentLang);
        startObserver();
    };

    globalThis.getFnbLang = () => currentLang;

    const boot = () => {
        startObserver();
        if (currentLang === "en") applyToSubtree(document.body, "en");
    };
    if (document.readyState === "loading") {
        window.addEventListener("DOMContentLoaded", boot);
    } else {
        boot();
    }
})();
