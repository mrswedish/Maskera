# Maskera

Maskera är ett snabbt, helt lokalt skrivbordsverktyg med **två fristående arbetslägen** i sidhuvudet:

1. **Avidentifiera för AI** — automatisk identifiering och maskering av personuppgifter (PII), tekniska hemligheter och känslig kontext i svenska texter och dokument, samt lokal återställning (avmaskering) av AI-svar.
2. **Klassificera information (Grön / Gul / Röd)** — fristående informationsklassning och hanteringsstöd för texter och dokument *utan att maskera texten*, uppdelat i två pedagogiska frågor: *1. Vad innehåller informationen?* och *2. Hur får vi hantera informationen?*

Allt körs **100 % lokalt** på din dator utan molnanrop.

---

## Nedladdning & Versioner (GitHub Releases)

På [GitHub Releases](https://github.com/mrswedish/Maskera/releases) finns både den senaste versionen och föregående version utan Lager 4 sparade:

| Version | Innehåll | Länk |
|---|---|---|
| **v0.6.5 (`latest`)** | Windows & macOS (Apple Silicon) · Lager 1–3 + **valbar Helhetsbedömning (Lager 4 / Judge)** med `Gemma 4 E2B` (Metal GPU på macOS), svensk roll-/titeldetektering (`Roll/Titel`) samt skarpare Luhn-/intervallvalidering | [Hämta senaste (v0.6.5)](https://github.com/mrswedish/Maskera/releases/latest) |
| **v0.5.0 (Utan Judge)** | Lättviktsversion med enbart Lager 1–3 (~318 MB modeller, utan Lager 4 / Judge-funktionen) | [Hämta v0.5.0 (utan Judge)](https://github.com/mrswedish/Maskera/releases/tag/v0.5.0) |

---

## Gränssnitt & arbetsflöde

### 1. Ren startvy före granskning
![Maskera ren startvy med lägesväljare i sidhuvudet, verktygsrad, snabbprofiler och inklistrings-/dra-och-släpp-yta](docs/screenshots/maskera-start-light.png)

### 2. Avidentifiera för AI — granska, maskera och kontrollera känsliga avsnitt (Ljust tema)
![Maskera granskningsvy med AI-gatekeeper, röd och gul avsnittsmarkering samt maskerade personuppgifter](docs/screenshots/maskera-granskning-light.png)

### 3. Avidentifiera för AI — återställ (avmaskera) AI-svar med dokumentformatering (Mörkt tema)
![Maskera vy för att avmaskera AI-svar i mörkt tema med formaterad förhandsvisning redo för Word och Outlook](docs/screenshots/maskera-avmaskera-dark.png)

### 4. Klassificera information (Grön / Gul / Röd) — beslutsstöd utan maskering
![Maskera fristående läge för informationsklassning med Grön/Gul/Röd innehållsanalys, lagrings- och delningsstöd samt omaskerad dokumentvy](docs/screenshots/maskera-klassificera-light.png)

> **Interaktiv HTML-förhandsvisning:** Filen [`docs/screenshots/maskera-ui-demo.html`](docs/screenshots/maskera-ui-demo.html) är en fristående HTML-dump som använder applikationens faktiska stilmall (`src/index.css`) och kan öppnas direkt i en webbläsare (med `?view=setup`, `?view=empty`, `?view=mask`, `?view=table`, `?view=unmask` eller `?view=classify`) för att testa alla vyer, klicka mellan lägena och växla mellan **Ljust** och **Mörkt** tema.

---

## Två fristående arbetslägen

I båda lägena kan du klistra in text direkt från urklipp (`Ctrl+V` eller knappen **Klistra in**), skriva i editorn eller öppna/dra-och-släpp **Word (`.docx`, `.odt`), Excel (`.xlsx`, `.xls`, `.ods`), PDF (`.pdf`) eller textfiler (`.txt`, `.csv`, `.md`)** helt utan installerat Office-paket.

### Läge 1: Avidentifiera för AI

Välj snabbprofil (**AI-säker**, **Endast ID & kontakt** eller **Strikt**) och klicka **Granska & Maskera**. Maskera arbetar då i tre lager:

1. **Lager 1 — Struktur & Hemligheter (< 1 ms):** Förkompilerade reguljära uttryck med Luhn- och datumvalidering identifierar personnummer, samordningsnummer, organisationsnummer, e-post, telefonnummer, IBAN/Bankgiro/Plusgiro, betalkort, 16–22-siffriga tjänstekort/SITHS-kort, HSA-ID, interna intranätlänkar (`https://intranat...`) samt API-nycklar/JWT/privata nycklar.
2. **Lager 2 — Namngivna entiteter (Svensk BERT NER via `ort`):** Identifierar personnamn, organisationer, platser, tider och händelser i kontext (~33× snabbare exekvering via statiskt länkad Microsoft ONNX Runtime med flertrådad SIMD och längdsorterad mini-batchning).
3. **Lager 3 — Semantisk AI-gatekeeper (`EmbeddingGemma 2`):** Analyserar dokumentets avsnitt semantiskt (768-dimensionella inbäddningar) och skiljer på bedömningen **Före** respektive **Efter maskering**:
   - Om risken låg i rena identifierare (t.ex. ett SITHS-kortnummer och en intranätlänk som nu är bortmaskerade) blir statusen grön (**Redo för AI**).
   - Om brödtexten innehåller sakuppgifter som kan innebära bakvägsidentifiering eller sekretess även utan namn markeras avsnittet med tydlig förklaring som **Röd (`Hög känslighet`)** eller **Gul (`Gränsfall`)** — med möjlighet att redigera på plats eller klicka **Klarmarkera** efter manuell kontroll:
     - **Hälsa & Vård (GDPR Art. 9)** — diagnoser, sjukskrivning, behandling, symtom, vårdjournaler.
     - **Känslig personuppgift / Lagöverträdelse (GDPR Art. 9–10)** — brottsmisstanke, dom, socialtjänst, LVU/LVM, facklig/politisk/religiös tillhörighet.
     - **Tjänstekort, eID, Behörighet & Intranät** — SITHS-kort, e-legitimation, certifikat, reserv-/konsultkort och interna behörighetsrutiner.
     - **Affärskritiskt & Företagshemligheter** — opublicerade siffror, M&A-bud, marginaler, kundofferter, avtalsvillkor.
     - **Säkerhet, IT-arkitektur & Intern kod** — sårbarheter, penetrationstester, brandväggsregler, intern infrastruktur.
     - **HR & Personalärende** — lönesättning, medarbetarsamtal, rehabilitering, arbetsrättsliga ärenden.
4. **Sömlös redigering, kopiering & avmaskering av AI-svar:**
   - **Undanta med 1 klick:** Klicka (eller tryck `Retur`/`Mellanslag`) på ett markerat ord för att avmaskera/undanta det — säkerhetsbedömningen uppdateras direkt (< 1 ms).
   - **Redigera utan att tappa maskeringar:** Klicka direkt i ett stycke (och klicka utanför för att spara) eller använd knappen **Ändra källtext** — befintliga maskeringar i övriga texten bevaras automatiskt.
   - **Kopiera & avmaskera formaterat:** Klicka **Kopiera maskerad**, skicka texten till valfri AI-tjänst och klistra in svaret under **Avmaskera AI-svar**. Svaret återställs lokalt med originalnamn och renderas som formaterad dokumenttext (utan råa `**`- och `###`-tecken) som kopieras med både rik formatering (för Word/Outlook/Teams) och ren text.
   - **Portabel dokumentexport & avmaskering (`.docx` / `.xlsx`):** Spara maskerade kopior av Word- och Excel-filer med bibehållen layout, stilar och formler (inklusive ord som Word delat över flera `<w:r><w:t>`-element), och återställ AI-bearbetade `.docx`/`.xlsx`-filer via **Avmaskera .docx / .xlsx-fil**.

---

### Läge 2: Klassificera information (Grön / Gul / Röd)

När syftet inte är att skicka text till en AI-tjänst, utan att **stanna upp och få stöd i vilken skyddsnivå ett dokument eller utkast har inför lagring eller delning** (t.ex. i Teams, OneDrive, SharePoint eller verksamhetssystem), växlar du till **Klassificera information** i sidhuvudet.

I detta läge döljs alla maskeringsverktyg och originaltexten visas **helt omaskerad**. Analysen drivs av en fristående Rust-modul ([`src-tauri/src/info_classification.rs`](src-tauri/src/info_classification.rs)) med ren JSON-datamodell, förberedd för att i ett senare skede kunna brytas ut som ett separat system eller en centralt styrd servertjänst. Bedömningen skiljer tydligt på två frågor:

1. **Fråga 1 — Vad innehåller informationen?**
   - **GRÖN — Information som kan delas öppet:** Information avsedd att vara offentlig som kan spridas utan särskild risk — t.ex. publicerade broschyrer, tidtabeller, offentligt informationsmaterial och publicerade verksamhetsbeskrivningar (publika funktionsmejladresser som `info@`/`kundtjanst@` och servicenummer som `1177`/`0771` filtreras bort så att de inte ger falskt utslag).
   - **GUL — Information som vi behöver vara försiktiga med:** Intern arbetsinformation som inte är avsedd att spridas fritt, men som kan delas med rätt kollegor — t.ex. vanliga APT- och mötesanteckningar, interna arbetsmaterial, utkast till broschyrer (`utkast`, `arbetsmaterial`), intern bemannings- och verksamhetsplanering, interna rutiner, intranätlänkar samt personkopplade arbetskontaktuppgifter.
   - **RÖD — Information som kräver särskilt skydd:** Information som kan orsaka skada för en person, verksamheten eller organisationen om den hamnar i fel händer — patient- och vårduppgifter, skyddade personuppgifter/socialtjänst/lagöverträdelser, sekretessbelagda upphandlingsuppgifter och affärshemligheter, **känsliga personalärenden (HR)** (rehabilitering, varning/disciplinärende, individlön), säkerhetssystem/sårbarheter samt personnummer, SITHS-/kortnummer och kryptonycklar.
2. **Fråga 2 — Hur får vi hantera informationen?**
   - Visar pedagogisk vägledning för **Lagring**, **Delning** och **Typexempel** utifrån dokumentets färg, med en tydlig påminnelse om att bedömningen är ett lokalt beslutsstöd där det alltid är du som fattar det slutliga beslutet.
   - Nedanför korten visas dokumentets originaltext med eventuella gula och röda avsnitt tydligt utmärkta och förklarade.
3. **Valbar Helhetsbedömning — Lager 4 (Judge-funktionen med `Gemma 4 E2B`):**
   - Eftersom **Lager 3** (`EmbeddingGemma 2`) granskar enskilda textstycken och fragment på under 1 sekund kan lösryckta ord (t.ex. i ett kursreferat eller en metodguide) ibland ge ett för högt utslag.
   - I verktygsraden för **Klassificera information** (och *endast* i denna vy) finns därför det aktiva tillvalet **Helhetsbedömning (Lager 4)**.
   - Första gången du klickar på knappen visas en informationsruta där du aktivt tar ställning till att ladda ner och aktivera Judge-modellen (`Gemma 4 E2B`, ca **2,62 GB** lagringsutrymme, tar ca **3–8 sekunder extra** per klassificering).
   - När Lager 4 är aktivt läser modellen dokumentets inledning, rubriker, avslutning och de avsnitt som Lager 3 reagerat på för att bedöma **dokumentets helhet och syfte** samt skriva en kort motivering på svenska. Skarpa strukturfynd från Lager 1 (personnummer, bankkonton, kortnummer och lösenord/nycklar) behåller alltid **vetorätt för RÖD nivå**.
   - Du kan när som helst slå av Lager 4 i verktygsraden eller klicka **Ta bort Lager 4 (~2,6 GB)** för att radera modellfilen från datorn och frigöra lagringsutrymmet direkt.

---

### Vad detekteras i analysmotorerna?

| Kategori | Lager / Metod | Användning i läge 1 & 2 |
|---|---|---|
| Hemlighet/Nyckel | Lager 1 (Regex) | API-nycklar (`sk-...`, `AIza...`, `ghp_...`, `AKIA...`), JWT, PEM-nycklar, HSA-ID (`SE...`), intranät-URL:er (`https://intranat...`) |
| Personnummer | Lager 1 (Regex + datum) | `850515-1234`, `19850515-1234`, `701063-2391` (samordningsnummer) — ger direkt **Röd** signal vid informationsklassning |
| Organisationsnummer | Lager 1 (Regex) | `556614-5180` (skiljs automatiskt från personnummer via månadsfält >= 20) |
| Kortnummer | Lager 1 (Regex + Luhn / SITHS) | Betalkort (`4532-...` med Luhn) samt 16–22-siffriga tjänste-/SITHS-kort (`9752267235710527661`) |
| E-postadress | Lager 1 (Regex) | Personkopplad e-post (`namn@rjl.se`) skiljs från publika funktionsbrevlådor (`info@`, `kundtjanst@`) vid klassificering |
| Telefonnummer | Lager 1 (Regex) | Svenska telefonnummer (`+46...`, `070-...`), medan publika servicenummer (`1177`, `0771`, `020`) undantas från gulflaggning |
| Konto/Giro & IP-adress | Lager 1 (Regex + Luhn) | IBAN, Bankgiro, Plusgiro (med Luhn-validering och skydd mot intervall som `1-3 år` / `2024-2026`) samt publika IPv4-adresser (privata nät `10.x`, `192.168.x`, `127.x` filtreras bort) |
| Roll/Titel | Lager 1 (Ordlista + sammansättning) | Svenska yrkesroller, titlar och befattningar (`vårdenhetschef`, `överläkare`, `medicinsk sekreterare`, genitiv- och sammansättningsformer) — aktivt tillval (`+ Roll/Titel`) eller via profilen **Strikt** (`[ROLL A]`) |
| Person, Organisation, Plats, Tid, Händelse | Lager 2 (BERT NER) | Identifierar namngivna entiteter i svensk löptext (`Anna Lindberg`, `Vårdcentralen Eken`, `Jönköping`) |
| Semantisk kontext & Informationsnivå | Lager 3 (`EmbeddingGemma 2`) | Vård/hälsa, socialtjänst/lagbrott, upphandling/affärshemligheter, IT-säkerhet, känslig HR (Röd) samt APT-noteringar, utkast och intern planering (Gul) |
| Helhetsbedömning (Tillval i läge 2) | Lager 4 (`Gemma 4 E2B` / Judge) | Läser dokumentets helhet (inledning, rubriker, avslutning och flaggade stycken) och ger en kort svensk motivering; Lager 1 behåller alltid vetorätt för **Röd** nivå |

---

## Finjustera och "träna" EmbeddingGemma 2 med egna textexempel

Till skillnad från klassiska AI-modeller som kräver tung omträning av neurala vikter på GPU fungerar Lager 3 (`EmbeddingGemma 2`) som en **ankarbaserad inbäddningsklassificerare (Few-Shot Prototype Classifier)** med två separata uppsättningar referensankare:
- [`src-tauri/src/classifier.rs`](src-tauri/src/classifier.rs) (`PROTOTYPE_GROUPS` & `NEUTRAL_PROMPTS`) — styr AI-gatekeepern i **Avidentifiera för AI**.
- [`src-tauri/src/info_classification.rs`](src-tauri/src/info_classification.rs) (`INFO_GROUPS`, `INFO_GREEN_PROMPTS` & `INFO_BOILERPLATE_PROMPTS`) — styr signalsystemet (**Grön / Gul / Röd**) i **Klassificera information**.

Vid programstart omvandlas alla referensexempel (`task: classification | query: ...`) till L2-normaliserade 768-dimensionella vektorer på några tiotals millisekunder. När ett dokument granskas jämförs varje avsnitts vektor mot röda, gula och gröna/neutrala ankare, där marginalen mot närmaste gröna motexempel avgör om avsnittet klassas som grönt, gult eller rött.

Det innebär att klassificeringen löpande kan **"tränas" och kalibreras för en specifik verksamhet** genom att injicera fler textexempel i tre grupper:

1. **Röda textexempel (`level: "red"` / `severity: "high"`):**
   - Konkreta exempel på uppgifter som kräver särskilt skydd (t.ex. patient-/vårdanteckningar, sekretessbelagda upphandlingsunderlag, känsliga personal- och rehabiliteringsärenden eller sårbarhetsbeskrivningar).
2. **Gula textexempel (`level: "yellow"` / `severity: "medium"`):**
   - Exempel på intern arbetsinformation som medarbetare ska vara försiktiga med (t.ex. vanliga APT-anteckningar, opublicerade broschyrutkast, intern bemanningsplanering och lokala rutiner).
3. **Gröna / offentliga motexempel (`INFO_GREEN_PROMPTS` / `NEUTRAL_PROMPTS`):**
   - Exempel på publicerat och offentligt informationsmaterial (tidtabeller, öppna verksamhetsbeskrivningar, pressmeddelanden, patientbroschyrer för allmänheten) som **inte** ska gul- eller rödflaggas trots att de nämner vård, skola eller kollektivtrafik.

### Förberett för lokal verksamhetsanpassning eller central servertjänst
Eftersom `info_classification.rs` har en fristående datamodell och beräknar sina ankarvektorer dynamiskt vid uppstart kan klassificeringen framöver:
- Styras via en **centralt förvaltad JSON-profil** (t.ex. `organisationens_klassningsexempel.json`) som superanvändare och informationssäkerhetssamordnare uppdaterar med verksamhetsnära exempel.
- Lyftas ut till en **central intern servertjänst/API** med exakt samma JSON-kontrakt (`InfoClassificationReport`) om organisationen vill separera AI-avidentifiering och central informationsklassning i två egna verktyg.

---

## Tillgänglighet (WCAG 2.2 AA) & Tema

- **Ljust och mörkt tema:** Följer operativsystemets färgschema (`color-scheme: light dark` och CSS `light-dark()`) som standard, med möjlighet att växla direkt i sidhuvudet (**Ljust** / **Mörkt**) eller välja **System / Ljust / Mörkt** under **Filter** utan vit blinkning (FOUC) vid uppstart.
- **Kontraster & icke-färgberoende indikatorer (WCAG 1.4.1, 1.4.3 & 1.4.11):** Alla textfärger och kategorietiketter håller minst `4.5:1` kontrast, inmatningsfält och interaktiva ramar håller minst `3:1`, och trafikljusnivåerna (**Grön / Gul / Röd** respektive **Hög känslighet / Gränsfall**) kommuniceras alltid med **både ikon, textetikett och kantlinje** — samt stöd för `@media (prefers-contrast: more)` och Windows High Contrast (`@media (forced-colors: active)`).
- **Full tangentbordsnavigering:** Stöd för piltangentsnavigering i verktygsrader och dokumentflikar (`focusgroup`), tydliga `:focus-visible`-ramar, `aria-pressed` på läges- och profilknappar samt tangentbordsstyrning (`Retur`/`Mellanslag`/`Esc`) för både ordmarkeringar och styckeredigering.

---

## Hur fungerar arkitekturen?

```
Tauri 2-app (Rust-shell + WebView · Windows & macOS Apple Silicon)
  └── React 19-gränssnitt (TypeScript, WCAG 2.2 AA, Ljust/Mörkt tema)
        ├── Läge 1: Avidentifiera för AI (analyze_text + classify_document)
        ├── Läge 2: Klassificera information — Grön / Gul / Röd (classify_information_document)
        └── Lokala Rust-motorer (binär IPC + live-events)
              ├── Lager 1: Förkompilerad Regex- & valideringsmotor i `regex_rules.rs` + rollmotor i `roles.rs` (< 1 ms)
              ├── Lager 2: KBLab/bert-base-swedish-cased-ner via Microsoft ONNX Runtime (`ort`)
              ├── Lager 3a: AI-Gatekeeper i `classifier.rs` (EmbeddingGemma 2, 768d q4 ONNX)
              ├── Lager 3b: Fristående Informationsklassning i `info_classification.rs` (Grön / Gul / Röd)
              ├── Lager 4 (Tillval): Lokal Helhetsbedömning / Judge i `info_judge.rs` (Gemma 4 E2B via `llama-cpp-2`, Metal GPU på macOS)
              └── Dokumentmotor i `documents.rs`: Portabel läsning & formateringsbevarande export (.docx inkl. kommentarer, .xlsx, .pdf, .odt, .ods)
```

### Modeller & lokal lagring (engångsnedladdning eller offline-mapp)

Vid **första starten** kontrollerar Maskera om båda AI-modellerna finns lokalt. Om någon saknas visas en **välkomst- och installationsvy med gemensam förloppsindikator (`<progress>`)** som laddar ner och initierar båda modellerna i ett svep (~318 MB totalt). Vid alla efterföljande starter öppnas arbetsytan direkt utan väntetid:

- **Lager 2 (Svensk BERT NER, ~121 MB):** [`psvensk/bert-base-swedish-cased-ner-onnx`](https://huggingface.co/psvensk/bert-base-swedish-cased-ner-onnx)
- **Lager 3 (EmbeddingGemma 2, ~197 MB):** [`onnx-community/embeddinggemma-2-ONNX`](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX) (`model_q4.onnx`)
- **Lager 4 — Tillval i *Klassificera information* (Gemma 4 E2B Judge, ~2,62 GB):** [`unsloth/gemma-4-E2B-it-qat-GGUF`](https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF) (`gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf`) — laddas **aldrig** ner automatiskt vid start, utan enbart om användaren aktivt bekräftar **Helhetsbedömning (Lager 4)** i vyn *Klassificera information* (och kan tas bort med ett klick i verktygsraden).
- **Portabel / offline-installation:** Modellerna cachas i användarens lokala appdata-mapp, men kan även läggas i en `models/`-mapp bredvid `Maskera-portabel.exe` (`models/judge/` för Lager 4) eller väljas från valfri mapp/USB-sticka via knappen **Välj lokal modellmapp…** om datorn saknar internetåtkomst.

---

## Köra lokalt (källkod)

```bash
npm install
npm run tauri dev
```

## Bygga fristående app

```bash
# Kontrollera frontend + snabba Rust-enhetstester
npm run build
cargo test --manifest-path src-tauri/Cargo.toml -- --skip calibrate_

# Kör samtliga tester inklusive kalibrering av Grön/Gul/Röd & AI-gatekeeper (kräver nedladdad EmbeddingGemma 2)
cargo test --manifest-path src-tauri/Cargo.toml calibrate_ -- --nocapture

# Bygg release-paket (på macOS: MACOSX_DEPLOYMENT_TARGET=11.0 npm run tauri build)
npm run tauri build
```

Vid push till `main` bygger GitHub Actions automatiskt paket för både Windows och macOS:
1. **Windows — `Maskera-portabel.exe`:** Fristående fil som kan köras direkt utan installation eller administratörsrättigheter.
2. **Windows — `Maskera-installation` (`*-setup.exe`):** Vanlig Windows NSIS-installerare.
3. **macOS (Apple Silicon) — `Maskera_<version>_aarch64.dmg`:** Native ARM64-app med Metal GPU-acceleration för Lager 4 (kräver macOS 11.0+).

---

## Licens

Detta projekt är licensierat under **MIT-licensen** — se [LICENSE](LICENSE) för fullständig licenstext.

Copyright © 2026 Patrik Svensk.
