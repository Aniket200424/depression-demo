# Architecture Diagram - Mermaid Code

Copy the code below and use it in any Mermaid-compatible editor (GitHub README, Notion, Miro, etc.)

## Full System Architecture

```mermaid
graph TB
    A["📱 User Frontend<br/>Streamlit UI<br/>Port 8501"] -->|HTTP| B["🚪 Gateway<br/>FastAPI<br/>Port 8000"]
    
    B -->|async| C["🎙️ OpenSMILE<br/>Audio LLDs<br/>Port 8001<br/>Output: T×25"]
    B -->|async| D["🎵 VGGish<br/>Audio Embeddings<br/>Port 8003<br/>Output: T×128"]
    B -->|async| E["👁️ OpenFace 2.0<br/>Facial Features<br/>Port 8004<br/>Output: T×136 + T×45"]
    
    C -->|Features| F["🧠 D-Vlog TCN<br/>Model 1<br/>Port 8010"]
    E -->|Landmarks| F
    
    D -->|Features| G["🔬 MDD ADFNet<br/>Model 2<br/>Port 8011"]
    E -->|AU+Pose+Gaze| G
    
    F -->|P depression| H["📊 Report Agent<br/>Clinical Report<br/>Port 8020"]
    G -->|P depression| H
    
    H -->|JSON Response| I["📋 Results Display<br/>Risk Assessment<br/>Recommendations"]
    I -->|Show to User| A
    
    style A fill:#3498db,stroke:#2980b9,color:#fff
    style B fill:#e74c3c,stroke:#c0392b,color:#fff
    style C fill:#f39c12,stroke:#d68910,color:#fff
    style D fill:#f39c12,stroke:#d68910,color:#fff
    style E fill:#f39c12,stroke:#d68910,color:#fff
    style F fill:#9b59b6,stroke:#8e44ad,color:#fff
    style G fill:#9b59b6,stroke:#8e44ad,color:#fff
    style H fill:#27ae60,stroke:#229954,color:#fff
    style I fill:#16a085,stroke:#138d75,color:#fff
```

## Feature Extraction Pipeline

```mermaid
graph LR
    A["Video Input<br/>MP4/AVI/MOV"] -->|Extract Audio| B["Audio Stream<br/>16kHz"]
    A -->|Extract Frames| C["Video Frames<br/>@30fps"]
    
    B -->|100ms windows| D["🎙️ OpenSMILE<br/>eGeMAPS LLDs"]
    B -->|960ms windows| E["🎵 VGGish<br/>VGG Embeddings"]
    
    C -->|Face Detection| F["👁️ OpenFace 2.0"]
    
    D -->|T×25| D1["Acoustic<br/>Features"]
    E -->|T×128| E1["Audio<br/>Embeddings"]
    F -->|T×136| F1["Landmarks<br/>68 points"]
    F -->|T×45| F2["AU+Pose+Gaze<br/>45 dimensions"]
    
    D1 --> G["✅ Feature Fusion"]
    F1 --> G
    
    E1 --> H["✅ Feature Fusion"]
    F2 --> H
    
    G -->|T×161| I["🧠 D-Vlog TCN<br/>Inference"]
    H -->|T×173| J["🔬 MDD ADFNet<br/>Inference"]
    
    I -->|P depression| K["📊 Combined<br/>Results"]
    J -->|P depression| K
    
    style D fill:#f39c12,color:#fff
    style E fill:#f39c12,color:#fff
    style F fill:#f39c12,color:#fff
    style I fill:#9b59b6,color:#fff
    style J fill:#9b59b6,color:#fff
    style K fill:#27ae60,color:#fff
```

## Inference Models Detail

```mermaid
graph TB
    subgraph DVlog["D-Vlog TCN"]
        D1["Input: T×161<br/>Audio(25) + Visual(136)"]
        D2["Causal Conv1d Layers<br/>Dilated Convolutions"]
        D3["Residual Connections"]
        D4["Temporal Pyramid<br/>Pooling"]
        D5["FC Layers"]
        D6["Output: P depression"]
        
        D1 --> D2 --> D3 --> D4 --> D5 --> D6
    end
    
    subgraph MDD["MDD ADFNet"]
        M1["Input: T×173<br/>Audio(128) + Visual(45)"]
        M2["Audio Stream<br/>FC + Attention"]
        M3["Visual Stream<br/>FC + Attention"]
        M4["Cross-Modal<br/>Attention Fusion"]
        M5["LSTM/GRU<br/>Temporal"]
        M6["Multi-Head<br/>Attention Pooling"]
        M7["Output: P depression"]
        
        M1 --> M2
        M1 --> M3
        M2 --> M4
        M3 --> M4
        M4 --> M5 --> M6 --> M7
    end
    
    Ensemble["10-Fold Ensemble"]
    Ensemble -->|Average| Result["Final<br/>P depression"]
    
    D6 --> Result
    M7 --> Result
    
    style DVlog fill:#9b59b6,stroke:#8e44ad,color:#fff
    style MDD fill:#9b59b6,stroke:#8e44ad,color:#fff
    style Result fill:#27ae60,stroke:#229954,color:#fff
```

## Data Flow Sequence

```mermaid
sequenceDiagram
    actor User
    participant Frontend as 🎨 Frontend<br/>Streamlit
    participant Gateway as 🚪 Gateway<br/>FastAPI
    participant Audio as 🎙️ Feature<br/>Extraction
    participant Models as 🧠 Inference<br/>Models
    participant Report as 📊 Report<br/>Agent
    
    User->>Frontend: Upload video
    Frontend->>Gateway: POST /analyze
    
    par Audio Features
        Gateway->>Audio: OpenSMILE extract
        Audio-->>Gateway: T×25 features
    and Visual Features
        Gateway->>Audio: OpenFace extract
        Audio-->>Gateway: T×136 + T×45
    and Embeddings
        Gateway->>Audio: VGGish extract
        Audio-->>Gateway: T×128 features
    end
    
    par D-Vlog Inference
        Gateway->>Models: D-Vlog predict
        Models-->>Gateway: P(depression)
    and MDD Inference
        Gateway->>Models: MDD predict
        Models-->>Gateway: P(depression)
    end
    
    Gateway->>Report: Generate report
    Report-->>Gateway: Clinical report
    Gateway-->>Frontend: Results JSON
    Frontend-->>User: Display results
```

## Service Dependencies

```mermaid
graph TB
    FE["Frontend<br/>Port 8501"]
    GW["Gateway<br/>Port 8000"]
    
    OSM["OpenSMILE<br/>Port 8001"]
    VGG["VGGish<br/>Port 8003"]
    OPF["OpenFace<br/>Port 8004"]
    
    TCN["D-Vlog TCN<br/>Port 8010"]
    MDD["MDD ADFNet<br/>Port 8011"]
    
    RPT["Report Agent<br/>Port 8020"]
    
    FE -->|depends on| GW
    
    GW -->|calls| OSM
    GW -->|calls| VGG
    GW -->|calls| OPF
    
    GW -->|calls| TCN
    GW -->|calls| MDD
    
    GW -->|calls| RPT
    
    OSM -->|needs| GPU["GPU/CPU"]
    VGG -->|needs| GPU
    OPF -->|needs| GPU
    TCN -->|needs| GPU
    MDD -->|needs| GPU
    
    style FE fill:#3498db,color:#fff
    style GW fill:#e74c3c,color:#fff
    style OSM fill:#f39c12,color:#fff
    style VGG fill:#f39c12,color:#fff
    style OPF fill:#f39c12,color:#fff
    style TCN fill:#9b59b6,color:#fff
    style MDD fill:#9b59b6,color:#fff
    style RPT fill:#27ae60,color:#fff
    style GPU fill:#95a5a6,color:#fff
```

---

## How to Use These Diagrams

### Option 1: GitHub README
Add this to your main README.md:
```markdown
## System Architecture

```mermaid
[paste the diagram code here]
```
```

### Option 2: Mermaid Live Editor
Visit https://mermaid.live/ and paste the code directly

### Option 3: Notion
1. Add a `/mermaid` block
2. Paste the code

### Option 4: Markdown Editors
Most modern markdown editors (VS Code with Mermaid extension, Obsidian, etc.) support mermaid diagrams natively.
