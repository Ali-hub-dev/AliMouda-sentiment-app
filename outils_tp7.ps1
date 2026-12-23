function Send-Json {
    param([string]$Url, [hashtable]$Corps)
    $json = ConvertTo-Json -InputObject $Corps -Depth 10
    Invoke-RestMethod -Method Post -Uri $Url -Body ([Text.Encoding]::UTF8.GetBytes($json)) -ContentType 'application/json; charset=utf-8' -TimeoutSec 600
}

function Get-RagStats {
    param([string]$Api = 'http://127.0.0.1:8000')
    Invoke-RestMethod -Uri "$Api/v1/rag/stats"
}

function Ask-Rag {
    param([string]$Question, [string]$Tp, [int]$K = 4, [string]$Api = 'http://127.0.0.1:8000')
    $corps = @{question = $Question; k = $K}
    if ($Tp) { $corps.tp = $Tp }
    Send-Json "$Api/v1/rag/ask" $corps
}

function Test-Ollama {
    param([string]$Ollama = 'http://127.0.0.1:11434/v1')
    Invoke-RestMethod -Uri "$Ollama/models"
}

function Ask-Llm {
    param([string]$Question, [string]$Modele = 'qwen2.5:3b', [string]$Ollama = 'http://127.0.0.1:11434/v1')
    Send-Json "$Ollama/chat/completions" @{model = $Modele; messages = @(@{role = 'user'; content = $Question}); stream = $false}
}
