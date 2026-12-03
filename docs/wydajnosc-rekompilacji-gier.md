---
provider: openai
title: Wydajność rekompilacji gier
exported_at: 2026-12-03T19:58:22.196Z
turns: 10
---

# Wydajność rekompilacji gier

## User

pytanie techniczne, co wlasciwie w recomp blokuje wydajnosc? ja obstawiam fakt ze shadery sa "unwinded" i trzeba przewalac duzo po pamieci. translacja CPU to pikus, karta graficzna tez zazwyczaj lepsza na PC.

## ChatGPT

Zakładam, że mówimy o **rekompilacji gier konsolowych do natywnego kodu PC (recomp)**, a nie o klasycznej emulacji.

Twoja intuicja dotycząca GPU i pamięci jest częściowo słuszna. Natomiast nie upatrywałbym głównego problemu w samym rozwijaniu shaderów (loop unrolling), lecz w niedopasowaniu modelu wykonawczego i modelu pamięci konsoli do architektury PC.

Rekompilacja instrukcji CPU jest stosunkowo dobrze rozwiązywalnym problemem. Znacznie trudniejsze jest zachowanie semantyki całego systemu, szczególnie komunikacji CPU–GPU.

## 1. Gdzie faktycznie tracimy wydajność?

| Element | Potencjalny narzut |
|---|---|
| Translacja instrukcji CPU AOT | Niski–średni |
| Emulacja rejestrów i adresowania CPU | Średni |
| Translacja shaderów offline | Praktycznie zerowy podczas gry |
| Nieoptymalny kod wynikowy shaderów | Średni–wysoki |
| Translacja poleceń GPU | Wysoki |
| Synchronizacja CPU–GPU | Bardzo wysoki |
| Kopiowanie RAM–VRAM | Potencjalnie bardzo wysoki |
| Konwersja formatów i układu tekstur | Średni–wysoki |
| Kompilacja pipeline states | Wysoki, chwilowy |

To jakościowa ocena potencjalnych narzutów, a nie uniwersalny benchmark.

## 2. Zunifikowana pamięć – tutaj możesz mieć sporo racji

Porównajmy architekturę Switcha z Twoim PC wyposażonym w RTX 3090.

<card gap={3}>
  <title size="sm">Konsola – zunifikowana pamięć</title>
  ![CPU ARM64 - Logika gry](wydajnosc-rekompilacji-gier_assets/01-cpu-arm64-logika-gry.svg)
  <divider/>
  <title size="sm">PC – dedykowana pamięć GPU</title>
  ![CPU x86-64 - Recompiled code](wydajnosc-rekompilacji-gier_assets/02-cpu-x86-64-recompiled-code.svg)
</card>

| Parametr | Switch 1 | Twój RTX 3090 |
|---|---:|---:|
| Przepustowość pamięci GPU | 25,6 GB/s | 936 GB/s |
| Moc FP32 | ok. 0,4 TFLOPS | 35,6 TFLOPS |
| Transfer pomiędzy RAM a VRAM | Nie wymaga PCIe | do 31,5 GB/s¹ |

¹ Teoretyczna przepustowość PCIe 4.0 ×16 w jednym kierunku.

Masz niemal 37 razy większą przepustowość lokalnej pamięci GPU i około 90 razy większą teoretyczną moc obliczeniową FP32. Ale jeśli gra zakłada współdzielenie struktur pomiędzy CPU i GPU, część tej przewagi może zostać zmarnowana.

Co więcej, problemem często nie jest sama przepustowość PCIe, tylko **latencja i konieczność zatrzymania potoku wykonawczego**.

## 3. Czy shadery rzeczywiście mogą być „unwinded”?

Tak, ale rozróżniłbym kilka zjawisk:

- **Loop unrolling** – rozwijanie pętli, zwiększające rozmiar kodu.
- **Register pressure** – nadmierne wykorzystanie rejestrów przez przetłumaczony shader.
- **Register spilling** – przenoszenie zmiennych z rejestrów do pamięci lokalnej wątków GPU.
- **Reduced occupancy** – mniejsza liczba warpów wykonywanych równocześnie z powodu zużycia rejestrów.
- **Instruction expansion** – zastąpienie jednej instrukcji oryginalnego GPU kilkoma instrukcjami docelowego GPU.

Podejrzewam, że najbardziej chodzi Ci o połączenie tych zjawisk, szczególnie register spilling.

```html
<box border radius="lg" padding={3} gap={2}>
  <title size="sm">Przykładowy efekt złej rekompilacji shadera</title>
  <caption>Wartości ilustracyjne, nie wynik pomiaru</caption>
  <grid columns={2} gap={3}>
    <grid-item>
      **Shader natywny**
      <text size="sm">32 rejestry na wątek</text>
      <svg viewBox="0 0 140 90" width="100%">
        {#each Array.from({length:32}) as _,i}
          <rect x={4+(i%8)*17} y={4+Math.floor(i/8)*20} width="14" height="16" rx="2" fill="#16a34a" fillOpacity=".75"/>
        {/each}
      </svg>
      <caption>Więcej aktywnych warpów</caption>
    </grid-item>
    <grid-item>
      **Shader po recomp**
      <text size="sm">128 rejestrów na wątek</text>
      <svg viewBox="0 0 140 90" width="100%">
        {#each Array.from({length:32}) as _,i}
          <rect x={4+(i%8)*17} y={4+Math.floor(i/8)*20} width="14" height="16" rx="2" fill={i<8?"#16a34a":"#64748b"} fillOpacity={i<8?.75:.15}/>
        {/each}
      </svg>
      <caption>Mniej aktywnych warpów</caption>
    </grid-item>
  </grid>
</box>
```

GPU traci przez to zdolność ukrywania opóźnień dostępu do pamięci. W skrajnym przypadku shader, który powinien być compute-bound, zaczyna być memory-bound.

Jednak rekompilator wykorzystujący HLSL lub SPIR-V daje współczesnemu kompilatorowi GPU możliwość ponownej optymalizacji kodu. Tak działa np. XenosRecomp.

## 4. Są już konkretne pomiary recomp

Znalazłem bardzo ciekawą analizę rekompilacji Forza Horizon z Xboxa 360 w projekcie Pinyon Shift.

W pomiarze wyścigu przy 60 FPS oszacowano następujący narzut CPU przypadający na klatkę:

<card gap={3}>
  <caption>Czas CPU sumowany po wszystkich wątkach</caption>
  {#each [{n:"Obsługa poleceń GPU i submission",v:10.15,r:"9,6–10,7 ms"},{n:"Obsługa stanu emulowanego CPU",v:6.35,r:"4,3–8,4 ms"},{n:"Polling i synchronizacja",v:2.75,r:"1,5–4,0 ms"}] as item}
    {item.n}
**{item.r}**
  {/each}
  <divider/>
  Szacowany udział narzutu w całkowitym czasie CPU
40–60%
  <caption>Źródło: Pinyon Shift, pomiary na urządzeniu Odin. To czas procesora, a nie czas wyświetlania pojedynczej klatki.</caption>
</card>

Największym problemem w tym przypadku nie była przetłumaczona logika gry, lecz warstwa obsługi GPU.

## 5. Recomp można zrobić na różnych poziomach

<card gap={3}>
  <title size="sm">Recomp podstawowy</title>
  Natywnie skompilowana logika gry
  
  Oryginalny konsolowy renderer
  
  **Emulacja poleceń GPU**
_Rejestry, bufory, formaty, synchronizacja_
  
  Vulkan / DirectX 12
  <divider/>
  <title size="sm">Recomp z natywnym rendererem</title>
  Natywnie skompilowana logika gry
  
  **Przepisany renderer**
_Natywne zarządzanie zasobami i shaderami_
  
  Vulkan / DirectX 12
</card>

W drugim przypadku zbliżamy się wydajnościowo do prawdziwego portu gry.

## 6. Jak sprawdziłbym Twoją hipotezę?

Na Twoim RTX 3090 użyłbym NVIDIA Nsight Graphics i zbadał następujące parametry:

| Obserwacja | Prawdopodobny bottleneck |
|---|---|
| GPU utilization 40%, niski FPS | CPU, submission lub synchronizacja |
| GPU utilization 99%, niskie wykorzystanie ALU | Pamięć lub zależności instrukcji |
| Wysoki local memory traffic | Register spilling |
| Niska achieved occupancy | Register pressure |
| Wysoki PCIe traffic | Kopiowanie RAM–VRAM |
| Duże przerwy między draw calls | Narzut warstwy translacyjnej |
| Dużo barriers i fences | Synchronizacja zasobów |

Ciekawym eksperymentem byłoby również uruchomienie rekompilacji na Apple Silicon. Zunifikowana pamięć pozwala tam potencjalnie wyeliminować część kopiowania danych, pod warunkiem że runtime rzeczywiście z niej korzysta.

**Moim zdaniem przyszłość wydajnego recomp leży nie tyle w coraz lepszej translacji instrukcji, ile w semantycznej rekompilacji całych podsystemów.** Rozpoznajemy, co oryginalny kod chce osiągnąć, i zastępujemy cały mechanizm natywnym odpowiednikiem, zamiast wiernie odtwarzać każdą operację sprzętową konsoli.

W idealnym przypadku recomp powinien zachowywać rezultat obliczeń, ale niekoniecznie sposób ich wykonywania.

## User

nie zamierzam nic sprawdzac, chce sobie wyrobic intuicje. a powiedz mi Xbox Series X to jakie ma GPU ? Czy to bedzie kompatybilne z RTX czy trzeba robic translacje i jesli jakas to przez co?

## ChatGPT

Xbox Series X ma **niestandardowy układ AMD RDNA 2**, czyli architekturę zupełnie inną niż NVIDIA Ampere (RTX 3090).

| Parametr | Xbox Series X | RTX 3090 |
|---|---:|---:|
| Architektura | RDNA 2 | Ampere |
| Moc FP32 | 12,15 TFLOPS | 35,6 TFLOPS |
| Jednostki obliczeniowe | 52 CU | 82 SM |
| Organizacja wątków | Wave32 / Wave64 | Warp32 |
| Pamięć | Zunifikowana GDDR6 | Dedykowana GDDR6X |
| Ray tracing | Sprzętowy | Sprzętowy |

**Kod maszynowy shaderów Xboxa nie jest kompatybilny z RTX.** Co więcej, nie należy zakładać pełnej kompatybilności binarnej nawet z desktopowym Radeonem RDNA 2.

Natomiast obie architektury obsługują DirectX 12, co daje nam potencjalnie bardzo dobrą wspólną warstwę abstrakcji.

## 1. Przez co przechodzi translacja?

Co ciekawe, projekt [XCL – Xbox Series Compatibility Layer](https://github.com/xcl-dev/xcl) realizuje dokładnie taki mechanizm. Shadery dystrybuowane w badanych grach Xboxa zawierają kod maszynowy RDNA 2, a nie użyteczny, przenośny DXIL.

<card gap={2}>
  <grid columns={2} gap={3}>
    <grid-item>
      <title size="sm">Normalna gra PC</title>
      HLSL — kod źródłowy
      
      DXC Compiler
      
      DXIL
      
      NVIDIA Driver
      
      Ampere ISA (SASS)
    </grid-item>
    <grid-item>
      <title size="sm">Xbox → PC (XCL)</title>
      RDNA 2 ISA
      
      Dekompilacja do HLSL
      
      DXC Compiler
      
      DXIL
      
      NVIDIA Driver
      
      Ampere ISA (SASS)
    </grid-item>
  </grid>
  <caption>DXIL – DirectX Intermediate Language, reprezentacja pośrednia oparta na LLVM.</caption>
</card>

Czyli następuje powrót z niskiego poziomu na wysoki, a następnie ponowna kompilacja na niski.

Trochę tak, jakbyś zdekompilował zoptymalizowany assembler x86 do C, a następnie skompilował go na ARM. Informacja o pierwotnej intencji programisty została częściowo utracona.

## 2. Wave64 kontra Warp32

Tutaj mamy bardzo konkretny przykład straty wydajności.

AMD RDNA 2 potrafi operować na grupach 32 lub 64 wątków. NVIDIA operuje na grupach 32 wątków.

<card gap={3}>
  <text weight="medium" size="sm">AMD – jedna Wave64</text>
  ```html
<svg viewBox="0 0 320 48" width="100%">
    {#each Array.from({length:64}) as _,i}
      <rect x={2+i%32*10} y={2+Math.floor(i/32)*21} width="8" height="18" rx="1.5" fill="#dc6262"/>
    {/each}
  </svg>
```
  <caption>Sprzętowe operacje pomiędzy 64 wątkami</caption>
  
  <text weight="medium" size="sm">NVIDIA – dwa Warp32</text>
  ```html
<svg viewBox="0 0 320 85" width="100%">
    {#each Array.from({length:32}) as _,i}
      <rect x={2+i*10} y="2" width="8" height="18" rx="1.5" fill="#469c73"/>
      <rect x={2+i*10} y="64" width="8" height="18" rx="1.5" fill="#469c73"/>
    {/each}
    <path d="M160 23 V61 M155 29 L160 23 L165 29 M155 55 L160 61 L165 55" stroke="#d97706" strokeWidth="2" fill="none"/>
    <text x="172" y="39" fontSize="10" fill="currentColor">Wymiana danych</text>
    <text x="172" y="51" fontSize="10" fill="currentColor">i synchronizacja</text>
  </svg>
```
</card>

Jeżeli shader AMD wykorzystuje operacje między wątkami w obrębie Wave64, RTX musi odtworzyć ich semantykę za pomocą dwóch warpów. Może to wymagać dodatkowych operacji pamięciowych i synchronizacji.

Co ciekawe, dokumentacja XCL wprost wskazuje ten problem jako źródło spadku wydajności na kartach NVIDIA.

## 3. Kolejny problem – adresowanie pamięci

Oryginalny shader Xboxa może operować na adresach GPU, deskryptorach i strukturach pamięci specyficznych dla konsoli.

Rekompilator musi odtworzyć te operacje za pomocą mechanizmów dostępnych w desktopowym DirectX 12.

W rezultacie potencjalnie otrzymujemy:

- Więcej instrukcji obliczających adresy.
- Dodatkowe odczyty buforów.
- Większe zużycie rejestrów.
- Dodatkowe przebiegi compute.
- Więcej barier pamięciowych.

XCL przykładowo realizuje niektóre konsolowe shadery geometrii i NGG za pomocą połączenia przebiegu compute i mesh shaderów.

To właśnie tutaj Twoja intuicja dotycząca nadmiernego przemielania pamięci ma sens.

## 4. Czy Radeon byłby lepszy do recomp Xboxa?

Architektonicznie najbliższymi odpowiednikami GPU Xboxa są:

| GPU | Architektura | CU | FP32 |
|---|---|---:|---:|
| <Entity value="Radeon RX 6700 XT" category="product"/> | RDNA 2 | 40 | 13,2 TFLOPS |
| <Entity value="Xbox Series X" category="product"/> | RDNA 2 | 52 | 12,15 TFLOPS |
| <Entity value="Radeon RX 6800" category="product"/> | RDNA 2 | 60 | 16,2 TFLOPS |
| <Entity value="Radeon RX 6800 XT" category="product"/> | RDNA 2 | 72 | 20,7 TFLOPS |

Radeon ma naturalną przewagę w zachowaniu niektórych mechanizmów oryginalnego GPU, szczególnie Wave64. Nie oznacza to jednak automatycznie lepszej wydajności od RTX 3090 – jego przewaga w surowej mocy może zrekompensować narzut.

Teoretycznie można byłoby stworzyć backend tłumaczący bezpośrednio RDNA 2 ISA Xboxa na RDNA 2 ISA Radeona, pomijając HLSL i DXIL. Trzeba jednak rozwiązać problem ABI shaderów, sterowników, adresowania zasobów i integracji z potokiem graficznym.

## 5. CPU Xboxa nie wymaga nawet rekompilacji

I to jest największa różnica względem Nintendo Switch.

Xbox Series X ma procesor AMD Zen 2, czyli x86-64. Kod maszynowy gry może być wykonywany bezpośrednio przez procesor PC. XCL działa więc bardziej jak Wine niż klasyczny emulator – podstawia implementacje bibliotek systemowych.

| Element | Switch → PC | Xbox Series X → PC |
|---|---|---|
| CPU | ARM64 → x86-64 | Natywnie x86-64 |
| GPU | Maxwell → docelowe GPU | RDNA 2 → docelowe GPU |
| API graficzne | NVN → Vulkan itp. | D3D12.X → D3D12 |
| Pamięć | UMA → RAM/VRAM | UMA → RAM/VRAM |
| System | Własny system Nintendo | Zbliżony do Windows |

**Xbox Series X jest zatem wyjątkowo dobrym kandydatem do warstwy kompatybilności.** Gdyby Microsoft dystrybuował gry konsolowe również z przenośnym DXIL i korzystał ze wspólnego modelu API, usunąłby znaczną część problemu.

Moim zdaniem najciekawszym wyzwaniem pozostaje odzyskanie wysokopoziomowej semantyki shaderów z kodu maszynowego RDNA 2. Sama translacja jest jednorazowa i cache'owalna, ale jakość wygenerowanego kodu płacimy przy każdej renderowanej klatce.

## User

a przy RX9070xt trzeba by shadery tlumaczyc?

## ChatGPT

**Tak. RX 9070 XT wykorzystuje RDNA 4, podczas gdy Xbox Series X wykorzystuje RDNA 2.** Kod maszynowy shaderów nie jest gwarantowanie kompatybilny pomiędzy tymi generacjami.

Natomiast translacja potencjalnie może być znacznie mniej stratna niż w przypadku NVIDIA.

| Cecha | Xbox Series X | RX 9070 XT | RTX 3090 |
|---|---|---|---|
| Architektura | RDNA 2 | RDNA 4 | Ampere |
| Wave32 | Tak | Tak | Warp32 |
| Wave64 | Tak | Tak | Nie |
| Rejestry skalarne SGPR | Tak | Tak | Inny model |
| Rejestry wektorowe VGPR | Tak | Tak | Inny model |
| Moc FP32 | 12,15 TFLOPS | 48,7 TFLOPS | 35,6 TFLOPS |
| Przepustowość pamięci GPU | 560 GB/s* | 640 GB/s | 936 GB/s |

*Xbox osiąga 560 GB/s dla szybszego segmentu pamięci.

## Możliwe ścieżki translacji

<card gap={3}>
  <title size="sm">Uniwersalna rekompilacja</title>
  RDNA 2 ISA
  
  HLSL / DXIL
  
  <grid columns={2} gap={2}>
    <grid-item>
      RDNA 4 ISA
    </grid-item>
    <grid-item>
      Ampere ISA
    </grid-item>
  </grid>
  <divider/>
  <title size="sm">Hipotetyczna translacja bezpośrednia</title>
  RDNA 2 ISA
RDNA 4 ISA
  <caption>Bez odtwarzania wysokopoziomowego kodu shadera, ale z koniecznością dostosowania instrukcji, ABI i zasobów.</caption>
</card>

Ta druga ścieżka jest szczególnie interesująca. Można byłoby potencjalnie zachować:

- Podział obliczeń na instrukcje skalarne i wektorowe.
- Organizację rejestrów.
- Semantykę Wave64.
- Dużą część oryginalnego przepływu sterowania.
- Operacje między wątkami bez emulowania ich przez pamięć.

Nie oznacza to jednak, że standardowy sterownik AMD pozwoli po prostu załadować taki kod maszynowy. Potrzebny byłby odpowiedni backend i integracja ze sterownikiem.

**Intuicyjnie RDNA 2 → RDNA 4 przypomina translację pomiędzy dialektami tego samego języka, podczas gdy RDNA 2 → Ampere przypomina tłumaczenie pomiędzy różnymi językami.**

Gdybym projektował wyspecjalizowany recomp Xbox Series X, zdecydowanie rozważyłbym osobny backend dla AMD, omijający HLSL. To jednak potencjalna optymalizacja architektoniczna, a nie potwierdzona pomiarami przewaga RX 9070 XT nad RTX 3090.

## User

a jak sie ma do tego SPRIV-cross? da sie RDNA2 przetlumaczyc na to i pozniej skompilowac na RDNA 4 ?

## ChatGPT

Tak, **RDNA 2 → SPIR-V → RDNA 4** to jak najbardziej sensowna ścieżka translacji shaderów. Co więcej, pozwoliłaby obsługiwać również karty NVIDIA i Intel za pomocą tego samego rekompilatora.

Natomiast SPIR-V i SPIRV-Cross to dwie różne rzeczy:

- **SPIR-V** – standardowa reprezentacja pośrednia shaderów, wykorzystywana m.in. przez Vulkan.
- **SPIRV-Cross** – narzędzie tłumaczące SPIR-V na GLSL, HLSL lub Metal Shading Language.

SPIRV-Cross nie potrafi samodzielnie przetłumaczyć kodu maszynowego RDNA 2 na SPIR-V. Do tego potrzebny jest osobny frontend dekompilujący instrukcje AMD.

## 1. Jak wyglądałby taki pipeline?

<card gap={2}>
  **RDNA 2 ISA – Xbox**
_Oryginalny kod maszynowy shadera_
  
  **ISA Lifter / Decompiler**
_Odtworzenie semantyki, typów, SSA i przepływu sterowania_
  
  **SPIR-V**
_Przenośna reprezentacja pośrednia_
  
  SPIRV-Tools / spirv-opt
  
  <grid columns={3} gap={2}>
    <grid-item>
      **Vulkan AMD**
_ACO / AMD Compiler_
      
      RDNA 4
    </grid-item>
    <grid-item>
      **Vulkan NVIDIA**
_NVIDIA Compiler_
      
      Ampere
    </grid-item>
    <grid-item>
      **SPIRV-Cross**
_MSL + Metal Compiler_
      
      Apple GPU
    </grid-item>
  </grid>
</card>

Zauważ, że dla Vulkan w ogóle nie potrzebujesz SPIRV-Cross. Przydaje się on natomiast przy portowaniu na Metal lub DirectX (przez HLSL).

## 2. Czy SPIR-V jest wystarczająco niskopoziomowy?

Tak, i to jest jego ogromna zaleta. Potrafi reprezentować wiele mechanizmów obecnych bezpośrednio w architekturze GPU.

| Mechanizm RDNA | Odpowiednik SPIR-V |
|---|---|
| Operacje ALU | OpFAdd, OpFMul itd. |
| Wave intrinsics | GroupNonUniform Operations |
| Ballot | OpGroupNonUniformBallot |
| Shuffle | OpGroupNonUniformShuffle |
| LDS (Local Data Share) | Workgroup Memory |
| Atomics | OpAtomic* |
| Texture sampling | OpImageSample* |
| Rozgałęzienia | Branch / BranchConditional |
| Bariery pamięci | OpMemoryBarrier |
| Adresowanie wskaźnikowe | PhysicalStorageBuffer |

Nie trzeba więc rekonstruować oryginalnego HLSL. Można bezpośrednio emitować SPIR-V.

## 3. Gdzie pojawia się problem wydajnościowy?

Weźmy uproszczony przykład instrukcji RDNA 2:

```asm
s_load_dword s4, s[0:1], 0x10
v_mul_f32 v0, s4, v1
```

Pierwsza instrukcja ładuje wartość wspólną dla całej wave, druga mnoży ją przez indywidualną wartość każdego wątku.

RDNA rozdziela sprzętowo obliczenia skalarne i wektorowe.

Jeżeli rekompilator poprawnie odtworzy tę semantykę, kompilator RDNA 4 może ponownie wykorzystać jednostkę skalarną. Jeżeli natomiast potraktuje wszystko jako indywidualne operacje każdego wątku, a kompilator nie odzyska informacji o jednolitości wartości, może wygenerować mniej wydajny kod.

Podobnie jest z:

- maskami wykonania EXEC,
- divergent branching,
- dynamicznym adresowaniem rejestrów,
- operacjami Wave64,
- czasem życia zmiennych i alokacją rejestrów.

**Problemem nie jest ograniczenie SPIR-V, lecz jakość odzyskanej semantyki oryginalnego kodu.**

## 4. Która ścieżka byłaby najwydajniejsza?

| Ścieżka | Potencjał zachowania wydajności | Uniwersalność |
|---|---|---|
| RDNA 2 → RDNA 4 ISA | Bardzo wysoki | Niska |
| RDNA 2 → SPIR-V → RDNA 4 | Wysoki | Bardzo wysoka |
| RDNA 2 → SPIR-V → Ampere | Wysoki, zależny od shadera | Bardzo wysoka |
| RDNA 2 → HLSL → DXIL → RDNA 4 | Wysoki, zależny od dekompilatora | Wysoka |
| Interpretacja instrukcji RDNA 2 na GPU | Niski | Wysoka |

To ocena architektoniczna, nie wyniki benchmarków. Bezpośrednia translacja ISA nie musi być szybsza od ponownej optymalizacji przez współczesny kompilator.

## 5. A gdyby wykorzystać Mesa?

Tutaj robi się jeszcze ciekawiej. W otwartym stosie graficznym Mesa znajduje się kompilator ACO, wykorzystywany przez sterownik Vulkan RADV dla AMD.

Można byłoby rozważyć taki pipeline:

```text
RDNA 2 ISA
    ↓
Własny ISA Lifter
    ↓
Intermediate Representation
    ↓
SPIR-V
    ↓
NIR (Mesa IR)
    ↓
ACO
    ↓
RDNA 4 ISA
```

Albo nawet eksperymentalnie pominąć SPIR-V i generować bezpośrednio NIR.

Otwarty kompilator daje możliwość dostosowania optymalizacji pod specyfikę rekompilowanych shaderów.

Co najważniejsze, **cały ten proces może odbywać się offline**. Podczas gry GPU wykonuje już natywny kod RDNA 4, bez interpretacji czy translacji poszczególnych instrukcji.

Dlatego dobrze napisany rekompilator shaderów nie musi generować istotnego narzutu w runtime. Pozostaje jedynie kwestia jakości wygenerowanego kodu oraz odtworzenia konsolowego modelu zarządzania zasobami i pamięcią. I właśnie w tym drugim obszarze spodziewałbym się większych strat wydajności.

## User

a przypmnij mi architekture Switch 2, to byl Ampere?

## ChatGPT

Tak. **Nintendo Switch 2 wykorzystuje GPU NVIDIA Ampere (SM 8.6)**, czyli tę samą generację architektury co RTX 3060, 3070, 3080 i Twój RTX 3090.

Pierwszy Switch wykorzystuje natomiast znacznie starszą architekturę Maxwell.

| Parametr | <Entity value="Nintendo Switch 2" category="product"/> | <Entity value="GeForce RTX 3090" category="product"/> |
|---|---:|---:|
| Układ | Tegra T239 | GA102 |
| Architektura | Ampere | Ampere |
| SM | 12 | 82 |
| CUDA cores | 1 536 | 10 496 |
| FP32 | 3,07 TFLOPS | 35,58 TFLOPS |
| Przepustowość pamięci | 102 GB/s | 936 GB/s |
| Pamięć | 12 GB UMA | 24 GB VRAM |
| Mesh shaders | Tak | Tak |
| Ray tracing | Tak | Tak |
| Tensor cores | Tak | Tak |
| Warp size | 32 | 32 |

Parametry Switcha 2 w trybie docked.

## Co to oznacza dla recomp?

Teoretycznie masz trzy możliwe ścieżki:

| Translacja shaderów | Stopień trudności |
|---|---|
| Ampere → Ampere (RTX 3000) | Najniższy |
| Ampere → Ada / Blackwell | Pośredni |
| Ampere → RDNA 4 | Najwyższy |

To przewidywana trudność translacji na poziomie ISA, nie potwierdzony pomiar.

W przypadku RTX 3090 można byłoby potencjalnie zachować bardzo dużą część oryginalnych instrukcji maszynowych SASS, dostosowując jedynie adresowanie zasobów, ABI oraz konfigurację potoku graficznego.

Nie oznacza to automatycznie kompatybilności binarnej ani możliwości załadowania konsolowego shadera przez standardowy sterownik NVIDIA.

Co jednak szczególnie interesujące w kontekście naszej dyskusji:

- **CPU:** masz znacznie szybszy procesor, ale potrzebujesz translacji ARM64 → x86-64.
- **GPU:** masz tę samą rodzinę architektury i 11,6 razy większą teoretyczną moc FP32.
- **Pamięć:** masz 9,2 razy większą przepustowość lokalnej pamięci GPU, ale tracisz zalety UMA.

Przy odpowiednio zaprojektowanym backendzie Ampere → Ampere spodziewałbym się bardzo dobrych rezultatów.

Najciekawsza byłaby możliwość **ominięcia SPIR-V i zachowania oryginalnych instrukcji SASS wszędzie tam, gdzie są kompatybilne**, zamiast dekompilowania i ponownego kompilowania całego shadera. To jednak hipoteza projektowa, a nie gotowy mechanizm obsługiwany przez standardowe API graficzne.

## User

wiesz, fascynuje mnie ta unifikacja, ale mam wrazenie ze to polowa sukcesu, np. byl problem task/mesh shaderow + indirect draw. albo duzych opoznien czekania miedzy bufforami, albo groupowania draw. bez uruchomineia konkretnej gry, to wydaje sie wrecz nie mozliwe zrobic translacji wszystko do wszystkiego, bo to nie zawsze o to chodzi. prawda czy mit? skoro translacje CPU switch2 mozna zrobic na Mx, to czemu na GPU trudniej?

## ChatGPT

**Prawda – szczególnie jeśli celem jest zachowanie wydajności, a nie tylko poprawności renderowania.** Dotykasz fundamentalnej różnicy pomiędzy translacją CPU a translacją GPU.

CPU jest w dużej mierze maszyną wykonującą instrukcje. GPU jest natomiast całym systemem wykonawczym, obejmującym programowalne jednostki obliczeniowe, wyspecjalizowane jednostki sprzętowe, hierarchię pamięci, synchronizację oraz sposób dystrybucji pracy.

Możesz poprawnie przetłumaczyć wszystkie instrukcje shadera, a mimo to otrzymać renderer działający wielokrotnie wolniej. Problem może znajdować się zupełnie poza shaderem.

## 1. Dlaczego CPU Switcha 2 → Apple Silicon jest prostsze?

Oba procesory wykorzystują ARM64. Duża część instrukcji może być wykonywana natywnie, po uwzględnieniu różnic systemowych, ABI, rozszerzeń ISA i modelu zarządzania pamięcią.

W przypadku GPU abstrahujemy znacznie więcej:

| Obszar | CPU | GPU |
|---|---|---|
| Instrukcje arytmetyczne | Łatwo odwzorować | Łatwo odwzorować |
| Przepływ sterowania | Relatywnie prosty | Zależny od grup wątków |
| Dystrybucja pracy | W dużej mierze sprzętowa | Zależna od API i potoku |
| Synchronizacja | Względnie uniwersalne prymitywy | Zależna od etapów renderingu |
| Jednostki specjalizowane | Ograniczona liczba | Bardzo dużo |
| Organizacja pamięci | Relatywnie podobna | Silnie zależna od architektury |
| Optymalna kolejność operacji | Często ustalana sprzętowo | Często odpowiedzialność silnika |

Na CPU przeważnie tłumaczysz **program**. Na GPU musisz dodatkowo tłumaczyć **strategię wykonywania programu**.

## 2. Mesh shaders – idealny przykład Twojej teorii

Zobacz, jak wygląda oficjalna tabela funkcjonalności sprzętowych Metal:

| Funkcjonalność | M1 | M2 | M3 i nowsze |
|---|---|---|---|
| Mesh shading | Tak | Tak | Tak |
| Indirect mesh draw arguments | Nie | Nie | Tak |
| Indirect command buffers zawierające mesh draws | Nie | Nie | Tak |
| Sprzętowy ray tracing | Nie | Nie | Tak |

Apple samo rozróżnia te funkcjonalności w specyfikacji Metal.

Czyli samo wsparcie mesh shaders absolutnie nie gwarantuje możliwości efektywnego przeniesienia całego GPU-driven renderera.

Wyobraźmy sobie renderer roślinności na Switchu 2.

<card gap={3}>
  <title size="sm">Oryginalny pipeline – Ampere</title>
  Compute – culling 100 000 obiektów
  
  Indirect dispatch / arguments
  
  Task → Mesh shaders
  
  Rasteryzacja
  <caption>Całość pozostaje na GPU.</caption>
  <divider/>
  <title size="sm">Jedna z możliwych naiwnych translacji – M1</title>
  Compute – culling 100 000 obiektów
  
  GPU → CPU: odczyt wyników i oczekiwanie
  
  CPU generuje dispatch
  
  Object → Mesh shaders
  
  Rasteryzacja
</card>

Możesz mieć idealnie przetłumaczone shadery, a wydajność i tak spadnie przez wprowadzenie zależności pomiędzy CPU i GPU.

Natomiast człowiek znający przeznaczenie tego kodu mógłby przenieść culling do Object Shadera, użyć dispatchu o stałym rozmiarze albo zastosować klasyczny GPU-driven rendering przez ICB.

To już nie jest translacja. To refaktoryzacja algorytmu. Apple zresztą dokumentuje dokładnie problem takich kosztownych round-tripów.

## 3. Zunifikowana pamięć to nie zunifikowane cache

To bardzo ważne rozróżnienie.

CPU i GPU Apple Silicon mogą korzystać z tej samej pamięci fizycznej, ale nadal istnieją:

- rejestry i pamięć lokalna wątków,
- pamięć threadgroup,
- cache poszczególnych jednostek GPU,
- tile memory,
- system-level cache,
- właściwa pamięć RAM.

Synchronizacja nadal kosztuje, mimo że nie mamy transferu przez PCIe.

Co więcej, Apple wykorzystuje architekturę TBDR (Tile-Based Deferred Rendering), która szczególnie mocno polega na przetrzymywaniu danych w szybkiej pamięci wewnętrznej GPU.

<card gap={3}>
  <title size="sm">Renderer dopasowany do Apple GPU</title>
  ![Szybka pamięć wewnętrzna GPU - Geometry](wydajnosc-rekompilacji-gier_assets/03-szybka-pami-wewn-trzna-gpu-geometry.svg)
  <divider/>
  <title size="sm">Nieoptymalnie przetłumaczony renderer</title>
  ![Geometry - Lighting](wydajnosc-rekompilacji-gier_assets/04-geometry-lighting.svg)
  <caption>Ilustracja dwóch możliwych strategii wykonania tego samego algorytmu.</caption>
</card>

W obu przypadkach pamięć jest zunifikowana. A jednak drugi wariant generuje znacznie większy ruch w pamięci.

Apple wprost zaleca łączenie render passów, żeby uniknąć tego problemu.

## 4. Dlaczego grupowanie draw calls jest tak trudne?

Wyobraź sobie, że gra wykonuje 3000 draw calls.

Rekompilator widzi coś takiego:

```text
SetTexture(A)
Draw(32)
SetTexture(B)
Draw(64)
SetTexture(A)
Draw(128)
...
```

Człowiek znający silnik gry wie, że wszystkie te draw calls reprezentują drzewa, które można pogrupować według materiału, zastosować bindless textures, instancing albo meshlets.

Rekompilator tego nie wie.

Nie wie automatycznie, czy zmiana kolejności operacji nie popsuje blendingu, depth testu, efektów ubocznych shaderów lub zależności pomiędzy zasobami.

Ma do wyboru zachowawczą translację albo kosztowną analizę zależności. Niektóre zależności można ustalić statycznie, inne ujawniają się dopiero podczas wykonania gry.

## 5. Moim zdaniem istnieje pięć poziomów rekompilacji

| Poziom | Co tłumaczymy |
|---|---|
| L1 – ISA | Poszczególne instrukcje CPU/GPU |
| L2 – Shader | Całe programy GPU |
| L3 – API | Draw calls, dispatch, zasoby |
| L4 – Render Graph | Zależności, bariery, kolejność passów |
| L5 – Algorytm | Culling, oświetlenie, roślinność, geometria |

Większość klasycznych mechanizmów rekompilacji koncentruje się na L1–L3. Tymczasem największy potencjał optymalizacyjny może znajdować się w L4–L5.

### 6. Recomp wspomagany przez AI

Tutaj widzę ogromny potencjał dla agentów AI.

Zamiast tworzyć coraz bardziej skomplikowany uniwersalny translator, można byłoby opracować mechanizm specjalizujący rekompilację pod konkretną grę i architekturę docelową.



Trochę jak Profile-Guided Optimization (PGO), ale na poziomie całego renderera, a nie pojedynczego programu.

Nie twierdzę, że bez uruchomienia gry nie można stworzyć wydajnego uniwersalnego translatora. Można, szczególnie gdy architektury są podobne. Nie można jednak zagwarantować, że będzie on optymalny dla każdego algorytmu i każdej architektury.

**CPU recomp zachowuje przede wszystkim semantykę instrukcji. Idealny GPU recomp powinien zachowywać semantykę algorytmu, jednocześnie mając swobodę zmiany sposobu jego wykonania.**

Dlatego zunifikowana pamięć Apple Silicon rozwiązuje jeden duży problem Switcha 2, ale jednocześnie odmienna architektura GPU stwarza inne. Z kolei RTX 3090 reprezentuje sytuację odwrotną – podobna architektura GPU, ale odmienny model pamięci.

To, która maszyna lepiej poradzi sobie z rekompilacją konkretnej gry, zależy więc nie tylko od TFLOPS-ów i przepustowości, lecz również od tego, jakie założenia przyjęli autorzy jej renderera.

## User

hmmm a pamietam ze przenosilem task/mesh shader i indirect draw na kernel compute i niby to dzialalo, ale jakos wyraznie nie przybylo mocy, czy mozliwe ze nie bylo wykorzystania atutow Apple Silicon (zakladajac ze targetem bylby M1 lub M2) w stylu TBDR ?

## ChatGPT

Tak, to bardzo możliwe. Co więcej, **przeniesienie task/mesh shaderów do osobnego kernela compute mogło zastąpić brakującą funkcjonalność, ale jednocześnie pozbawić renderer części zalet sprzętowego potoku geometrycznego Apple GPU.**

Podejrzewam, że mogłeś uzyskać funkcjonalny odpowiednik mesh shadingu, ale nie jego wydajnościowy odpowiednik.

W przypadku M1 i M2 kluczowa jest nie tylko zunifikowana pamięć, lecz również **TBDR (Tile-Based Deferred Rendering)** oraz możliwość przekazywania danych pomiędzy etapami potoku bez zapisywania wszystkich wyników pośrednich w globalnych buforach.

## 1. Apple opisuje dokładnie Twój przypadek

W prezentacji WWDC [Transform your geometry with Metal mesh shaders](https://developer.apple.com/videos/play/wwdc2022/10162/) Apple wskazuje trzy wady generowania geometrii przez compute shader:

- Konieczność alokowania dodatkowych buforów geometrii.
- Konieczność używania dwóch command encoderów.
- Barierę synchronizacyjną ograniczającą równoległość wykonywania pracy.

Mesh shaders zostały wprowadzone między innymi po to, aby wyeliminować te problemy.

<card gap={3}>
  <title size="sm">Wariant A – emulacja mesh shader przez compute</title>
  ![Compute: culling + generowanie geometrii - Bufory w UMA](wydajnosc-rekompilacji-gier_assets/05-compute-culling-generowanie-geometrii-bu.svg)
  <divider/>
  <title size="sm">Wariant B – natywny pipeline Metal</title>
  ![Object shader — culling + LOD - Payload](wydajnosc-rekompilacji-gier_assets/06-object-shader-culling-lod-payload.svg)
  <caption>Drugi wariant nie wymaga jawnego globalnego bufora wygenerowanej geometrii między etapami.</caption>
</card>

## 2. Ile potencjalnie kosztuje samo przemielanie pamięci?

Załóżmy przykładowy renderer roślinności:

- 100 000 widocznych kęp trawy.
- 32 wierzchołki na kępę.
- 32 bajty na wierzchołek.
- 60 FPS.

{@body const [objects,setObjects]=DIL.useState(100000)}
{@body const [verts,setVerts]=DIL.useState(32)}
{@body const [bytes,setBytes]=DIL.useState(32)}
{@body const [fps,setFps]=DIL.useState("60")}
{@body const traffic=objects*verts*bytes*2*Number(fps)/1e9}
<card gap={3}>
  <title>Symulator narzutu buforowania geometrii</title>
  Widoczne obiekty**{objects.toLocaleString("pl-PL")}**
  <slider min={10000} max={300000} step={10000} value={objects} onChange={setObjects}/>
  Wierzchołki na obiekt{verts}
  <slider min={4} max={128} step={4} value={verts} onChange={setVerts}/>
  Bajty na wierzchołek{bytes}
  <slider min={16} max={64} step={8} value={bytes} onChange={setBytes}/>
  <segmented-control value={fps} onChange={setFps} options={[{"label":"30 FPS","value":"30"},{"label":"60 FPS","value":"60"},{"label":"120 FPS","value":"120"}]}/>
  <divider/>
  <grid columns={2}>
    <grid-item>
      <caption>Bufor geometrii</caption>
      <title size="xl" tabularNums={true}>{(objects*verts*bytes/1e6).toFixed(1)} MB</title>
    </grid-item>
    <grid-item>
      <caption>Zapis + odczyt</caption>
      <title size="xl" tabularNums={true}>{traffic.toFixed(2)} GB/s</title>
    </grid-item>
  </grid>
  {#each [{n:"M1",b:68.25},{n:"M2",b:100},{n:"M1 Pro",b:200},{n:"M1 Max",b:400}] as chip}
    {chip.n} — {chip.b} GB/s
**{(traffic/chip.b*100).toFixed(1)}%**
  {/each}
  <caption>Model zakłada jeden pełny zapis i odczyt bufora. Nie uwzględnia cache, indeksów, tekstur ani pozostałych operacji renderera. Nie jest to benchmark.</caption>
</card>

I to jeszcze przed właściwym renderowaniem. Oszczędności wynikające z cullingu mogą zostać skonsumowane przez koszt zapisu i odczytu danych pośrednich.

## 3. TBDR to jednak osobny mechanizm

Warto rozdzielić cztery atuty Apple Silicon:

| Mechanizm | Co oszczędza |
|---|---|
| UMA | Kopiowanie pomiędzy CPU a GPU |
| Object/Mesh pipeline | Globalne bufory geometrii |
| TBDR | Pracę fragment shaderów i ruch danych pikseli |
| Tile shaders / Imageblocks | Transfer wyników pośrednich między etapami renderowania |

Compute shader nie wyłącza TBDR podczas późniejszej rasteryzacji. Natomiast zwykły kernel compute nie korzysta automatycznie z tile memory tak jak tile shader.

Apple pozwala nawet wykonywać operacje obliczeniowe wewnątrz render passa, przetwarzając dane bezpośrednio w pamięci kafelków. Jest to szczególnie przydatne przy oświetleniu, G-bufferach i niektórych efektach postprocessingu.

## 4. Jak obszedłbym ograniczenia M1 i M2?

Tu jest pewna subtelność sprzętowa.

| Funkcjonalność | M1 | M2 | M3 |
|---|---|---|---|
| Object shader | Tak | Tak | Tak |
| Mesh shader | Tak | Tak | Tak |
| Klasyczny indirect draw | Tak | Tak | Tak |
| Indirect mesh draw | Nie | Nie | Tak |
| Dynamiczne uruchamianie mesh grid z Object Shadera | Tak | Tak | Tak |
| Tile shaders | Tak | Tak | Tak |

Źródło: specyfikacja Metal i dokumentacja mesh shaders.

Zamiast emulować cały pipeline przez compute, zastosowałbym **bezpośredni mesh dispatch o z góry określonym rozmiarze, ale z dynamicznym cullingiem wewnątrz Object Shadera**.

```cpp
// Schemat pseudokodu Metal Object Shader

if (!isVisible(cluster)) {
    return;
}

payload.lod = calculateLOD(cluster);
payload.clusterID = clusterID;

grid.set_threadgroups_per_grid(
    uint3(visibleMeshletCount, 1, 1)
);
```

W ten sposób nadal masz dynamiczne sterowanie ilością generowanej geometrii przez GPU, mimo braku indirect mesh draw na M1 i M2. Ceną jest uruchamianie Object Shadera również dla potencjalnie niewidocznych klastrów.

## 5. I to nas prowadzi z powrotem do recomp

Uniwersalny translator prawdopodobnie zrobiłby dokładnie to, co Ty w swoim eksperymencie: zastąpiłby niedostępną funkcjonalność za pomocą kernela compute i dodatkowych buforów.

Natomiast rekompilator rozumiejący intencję algorytmu mógłby zastosować zupełnie inne rozwiązanie.

| Translacja funkcjonalna | Translacja semantyczna |
|---|---|
| Task shader → Compute | Task shader → Object shader |
| Indirect mesh draw → Bufory + draw | Direct dispatch + dynamiczny mesh grid |
| Generowanie geometrii → RAM | Generowanie wewnątrz mesh pipeline |
| Wieloprzebiegowe oświetlenie | Single-pass + Imageblocks |
| Globalne bariery | Lokalne zależności, gdzie możliwe |

Nie znam dokładnej implementacji Twojego wcześniejszego eksperymentu, więc nie mogę przesądzić, co stanowiło jego bottleneck.

Ale coraz bardziej skłaniam się ku Twojej pierwotnej intuicji: **największym problemem rekompilacji GPU może być materializacja danych pośrednich w pamięci, które w oryginalnej architekturze nie musiały w ogóle opuszczać lokalnego potoku wykonawczego.**

I żadna zunifikowana pamięć sama w sobie tego nie naprawi.

## User

a to tekst: I've been working on the memory problem for over a week. When I saw they'd "solved" it, I was like "yeah right, mr. LARP." Now it's "oops, DMCA got us, we're stopping." Sure.

I also tested their main claim, that imported pages are 10–40× slower. They aren't. Copies and reads run at about the same speed as normal driver memory (~52–56 GB/s). That was never the problem.

Here's where the real bottleneck is (5090, 4K, DLSS Q, HW RT):

The Xbox has one memory pool shared by the CPU and GPU. A PC has two, and the GPU reading system RAM is ~15× slower than reading VRAM. So the game's data has to live in VRAM, and the emulator keeps the two copies in sync every frame. That syncing, not GPU power, is what limits FPS:

Finding what the game wrote. We re-protect ~700 memory blocks a frame and catch the write faults. That's 7–11 ms of protection changes plus 10–15 ms of threads waiting on one global lock. We copy ~32 MB a frame when only ~6 MB actually changed.
One thread does the critical work. One big command list (~14k calls) takes 25–34 ms to translate on a single thread, while the other threads sit half-idle.
The game waits on us. GPU results have to be copied back into game memory before we signal the fence the game waits on. Its render thread spins until then, so every delay above lands straight in the frame time.
At 8k+ draws a frame takes ~40 ms, and native 4K is only ~2 ms slower than DLSS. The GPU isn't the limit.

Not solved, but chipping away at it: my fixed test route went from 22 to 31 FPS average.

## ChatGPT

Autor wskazuje przede wszystkim na synchronizację pamięci, narzut translacji poleceń i blokowanie wątków CPU, a nie na wydajność samych shaderów.

Symulacja cząsteczek byłaby tutaj znacznie lepszym przypadkiem testowym niż fraktale, ponieważ można w niej niezależnie kontrolować:

- liczbę i rozmiar aktualizowanych buforów,
- stopień rozproszenia zmian w pamięci,
- liczbę draw calls,
- częstotliwość synchronizacji CPU–GPU,
- ilość danych odczytywanych zwrotnie przez CPU,
- stopień równoległości generowania command lists.

Fraktale obciążyłyby przede wszystkim jednostki obliczeniowe GPU, czyli właśnie ten element, który według autora **nie jest wąskim gardłem**.

Najciekawsze byłoby stworzenie syntetycznego workloadu, który symuluje założenia architektoniczne konsoli, a następnie znalezienie dwóch różnych, optymalnych strategii jego wykonania: jednej dla Apple Silicon, drugiej dla NVIDIA.

Wówczas badałbyś nie konkretną grę, lecz fundamentalny problem przenośności wydajności pomiędzy architekturami GPU.

## User

dokladnie, tzn. chcialbym znaleźć takie use case, gdzie appleowskie UMA daje rade, ale NVIDIA ze swym dualizmem RAM/VRAM juz nie. Mam M1 8 vore 16GB i RTX 3090 32GB. Czy mimo tej dysproporcji da sie wykazac ze jedno (Apple z m1 i uma) lepiej sobie radzi niz PC? czy przy takiej dysproporcji ciezko to zmierzyć, bo wszystko bedzie szybkie na PC. moze z proporcji?

## ChatGPT

Tak. **Da się skonstruować przypadek, w którym M1 będzie bezwzględnie szybszy od RTX 3090**, mimo ogromnej dysproporcji mocy obliczeniowej. Trzeba jednak testować nie wydajność obliczeń GPU, lecz koszt współpracy CPU i GPU nad wspólnym stanem.

RTX 3090 wygrywa, kiedy dane znajdują się w VRAM i GPU może długo pracować samodzielnie. Apple M1 ma potencjalną przewagę, kiedy CPU i GPU często modyfikują te same struktury danych i potrzebują wzajemnie swoich wyników.

I właśnie taki przypadek odpowiada problemowi opisanemu przez autora recomp.

## 1. Dysproporcja sprzętowa nie jest aż tak istotna

Zakładam, że masz 32 GB RAM w PC i standardowe 24 GB VRAM w RTX 3090.

| Parametr | M1 8-core GPU | RTX 3090 |
|---|---:|---:|
| FP32 | 2,6 TFLOPS | 35,6 TFLOPS |
| Pamięć GPU | 16 GB współdzielone | 24 GB dedykowane |
| Przepustowość lokalnej pamięci GPU | 68,3 GB/s | 936 GB/s |
| Dostęp GPU do pamięci systemowej | Bezpośredni | PCIe 4.0 |
| Limit magistrali CPU–GPU | Brak osobnego PCIe | 31,5 GB/s w jednym kierunku |



Zobacz, jak zmieniają się proporcje w zależności od rodzaju wykonywanej pracy.

<card gap={3}>
  <title size="sm">Teoretyczna przepustowość pamięci</title>
  {#each [{n:"RTX 3090 — lokalna VRAM",v:936,c:"#659b76"},{n:"M1 — wspólna RAM",v:68.3,c:"#6489bc"},{n:"RTX 3090 — PCIe ×16",v:31.5,c:"#c58e50"}] as item}
    {item.n}
**{item.v} GB/s**
  {/each}
  <caption>Limity teoretyczne, nie zmierzona wydajność aplikacji. M1 współdzieli przepustowość RAM między CPU i GPU.</caption>
</card>

RTX ma blisko 14-krotną przewagę w lokalnej przepustowości pamięci. Ale kiedy musi komunikować się z pamięcią systemową, sytuacja się odwraca.

## 2. Use case: CPU–GPU Memory Ping-Pong

Zaproponowałbym symulację cząsteczek, w której CPU i GPU są równoprawnymi uczestnikami obliczeń.

- CPU aktualizuje stan cząsteczek na podstawie logiki symulacji.
- GPU oblicza ich ruch i interakcje.
- CPU odczytuje wyniki i podejmuje kolejne decyzje.
- GPU wykonuje następną iterację.

Każda iteracja zależy od wyników poprzedniej.

<card gap={3}>
  <title size="sm">Apple M1 — jeden stan symulacji</title>
  ![CPU - Logika](wydajnosc-rekompilacji-gier_assets/07-cpu-logika.svg)
  <caption>Synchronizacja dostępu, bez konieczności utrzymywania dwóch kopii stanu.</caption>
  <divider/>
  <title size="sm">PC + RTX 3090 — wariant z kopiowaniem</title>
  ![CPU - Logika](wydajnosc-rekompilacji-gier_assets/08-cpu-logika.svg)
  <caption>Synchronizacja oraz przesyłanie zmodyfikowanych danych między pamięciami.</caption>
</card>

Metal umożliwia taki wspólny dostęp poprzez `MTLStorageMode.shared`. NVIDIA również oferuje zero-copy przez mapped pinned memory, ale w przypadku dedykowanego GPU dostęp nadal odbywa się przez magistralę.

## 3. Gdzie M1 może wyprzedzić RTX 3090?

Zbudowałem uproszczony model matematyczny. Możesz zmieniać ilość danych oraz ciężar obliczeń GPU i obserwować, gdzie następuje przecięcie charakterystyk obu architektur.

{@body const [mb,setMb]=DIL.useState(64)}
{@body const [iterations,setIterations]=DIL.useState(8)}
{@body const [compute,setCompute]=DIL.useState(0.5)}
{@body const [pcie,setPcie]=DIL.useState(25)}
{@body const apple=(2*mb/40+compute)*iterations}
{@body const nvidia=(2*mb/pcie+2*mb/750+compute/13.7)*iterations}
<card gap={3}>
  <title>Model CPU–GPU Ping-Pong</title>
  Rozmiar wspólnego stanu**{mb} MB**
  <slider min={8} max={256} step={8} value={mb} onChange={setMb}/>
  Wymiany CPU ↔ GPU na klatkę{iterations}
  <slider min={1} max={32} step={1} value={iterations} onChange={setIterations}/>
  Koszt arytmetyki GPU na M1{compute.toFixed(1)} ms
  <slider min={0} max={20} step={0.1} value={compute} onChange={setCompute}/>
  Efektywna przepustowość PCIe{pcie} GB/s
  <slider min={12} max={31} step={1} value={pcie} onChange={setPcie}/>
  <divider/>
  <grid columns={2}>
    <grid-item>
      <caption>Apple M1</caption>
      <title size="2xl" color={apple<nvidia?"success":"default"} tabularNums={true}>{apple.toFixed(1)} ms</title>
      <caption>{(1000/apple).toFixed(1)} FPS</caption>
    </grid-item>
    <grid-item>
      <caption>RTX 3090</caption>
      <title size="2xl" color={nvidia<apple?"success":"default"} tabularNums={true}>{nvidia.toFixed(1)} ms</title>
      <caption>{(1000/nvidia).toFixed(1)} FPS</caption>
    </grid-item>
  </grid>
  {#each [{n:"M1",v:apple,c:"#6489bc"},{n:"RTX 3090",v:nvidia,c:"#659b76"}] as item}
    {item.n}{item.v.toFixed(2)} ms
  {/each}
  <text weight="medium">{apple<nvidia?"M1":"RTX 3090"} jest w tym modelu { (Math.max(apple,nvidia)/Math.min(apple,nvidia)).toFixed(2)}× szybszy.</text>
  <caption>Model ilustracyjny: zakłada pełny transfer stanu w obu kierunkach na PC, efektywną przepustowość GPU 40 GB/s na M1 i 750 GB/s na RTX oraz idealne skalowanie arytmetyki według FP32. Pomija pracę CPU, cache, latencję synchronizacji i nakładanie operacji. To nie benchmark.</caption>
</card>

Najciekawsze jest znalezienie **crossover point** – punktu, w którym przewaga UMA przestaje kompensować przewagę obliczeniową RTX.

## 4. Porównanie proporcji będzie jeszcze ciekawsze

Zdecydowanie nie ograniczałbym się do porównania FPS. Zmierzyłbym względną degradację wydajności obu architektur wraz ze wzrostem częstotliwości komunikacji.

Przykładowy hipotetyczny wynik:

<card gap={3}>
  <title size="sm">Zachowana wydajność względem własnego GPU-only baseline</title>
  ![0% - 25%](wydajnosc-rekompilacji-gier_assets/09-0-25.svg)
  <caption>Hipotetyczne charakterystyki, które eksperyment miałby zweryfikować. Nie są to wyniki pomiarów.</caption>
</card>

Nawet jeżeli RTX 3090 pozostanie szybszy bezwzględnie, możesz wykazać, że jego architektura znacznie gorzej znosi określony rodzaj obciążenia.

To byłby wartościowy wynik również w kontekście recomp.

## 5. Zrobiłbym pięć wariantów tego samego benchmarku

| Wariant | Mechanizm |
|---|---|
| A – Apple UMA | Metal shared buffer |
| B – Apple dual memory | Dwa bufory z wymuszonym kopiowaniem |
| C – NVIDIA dual memory | Pinned RAM + VRAM + DMA |
| D – NVIDIA zero-copy | Bezpośredni dostęp GPU do mapped host memory |
| E – GPU only | Cała symulacja na GPU, jako punkt odniesienia |

Szczególnie interesujące będzie porównanie **A i B**, ponieważ na tym samym M1 możesz odizolować koszt sztucznego utrzymywania dwóch kopii pamięci. Warianty C i D pozwolą natomiast uczciwie wykorzystać możliwości NVIDIA.

## 6. Jak powiązać to bezpośrednio z problemem recomp?

Autor Twojego cytatu podał bardzo interesujące parametry:

| Parametr | Wartość |
|---|---:|
| Monitorowane bloki pamięci | ~700 |
| Faktycznie zmienione dane | 6 MB |
| Kopiowane dane | 32 MB |
| Polecenia w command list | ~14 000 |
| Draw calls | 8 000+ |
| Write amplification | 5,33× |

Co ciekawe, skopiowanie 32 MB przy efektywnej przepustowości 25 GB/s trwa zaledwie około 1,28 ms. Tymczasem autor raportuje wielokrotnie większe koszty ochrony pamięci, blokad i translacji poleceń.

Dlatego w drugim etapie benchmarku dodałbym:

- **Dirty page tracking** – losowe modyfikacje fragmentów wspólnej pamięci przez CPU.
- **Write amplification** – kopiowanie całych bloków zamiast zmodyfikowanych fragmentów.
- **Sparse updates** – tysiące rozproszonych aktualizacji.
- **GPU readback** – wyniki wymagane do kontynuacji logiki CPU.
- **Fence dependencies** – wymuszone zależności między etapami.

UMA może potencjalnie wyeliminować potrzebę śledzenia zmian wyłącznie na potrzeby synchronizowania dwóch kopii. Nie eliminuje jednak automatycznie barier, synchronizacji wykonania ani narzutu translacji command lists.

## 7. Jak nazwałbym ten eksperyment?

**Heterogeneous Memory Architecture Benchmark (HMAB)**

Nie testowałbyś wydajności GPU jako akceleratora obliczeniowego, ale wydajność CPU i GPU jako jednego współpracującego organizmu.

Możliwe, że Twój M1 z 2020 roku pokona RTX 3090 w pewnym zakresie obciążeń. Ale jeszcze ciekawsze byłoby ustalenie matematycznej charakterystyki tego zakresu.

**Nie chodzi o udowodnienie, że Apple ma szybsze GPU. Chodzi o wykazanie, że w pewnych klasach algorytmów przewaga architektury pamięci może być ważniejsza niż kilkunastokrotna przewaga mocy obliczeniowej.**
