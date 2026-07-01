# Agente de IA em tempo real para Unreal Engine

Serviço Python que conecta uma aplicação Unreal Engine à Gemini Live API por WebSocket. O projeto transmite áudio bidirecional, recebe o estado do tutorial BB84 e executa ferramentas controladas pela IA.

> Este repositório contém somente o serviço externo. O projeto Unreal e o protocolo de integração do lado da Unreal não estão incluídos.

## Funcionalidades

- áudio em tempo real entre Unreal e Gemini Live;
- descoberta UDP e bridge WebSocket local;
- contexto estruturado do tutorial BB84;
- busca semântica local em fontes fornecidas pelo usuário;
- runners locais de texto e áudio para testes sem abrir a Unreal.

## Requisitos

- Windows 10 ou 11;
- Python 3.12 de 64 bits (Python 3.11 também é aceito pelo script);
- chave da Gemini API;
- microfone e saída de áudio apenas para o runner de áudio local.

Python 3.14 não é recomendado: o PyAudio 0.2.14 não fornece wheel compatível e exige uma compilação nativa do PortAudio.

## Instalação

Clone o repositório e, na pasta do projeto, execute:

```bat
criar_venv.bat
copy .env.example .env
```

Edite o `.env` e informe `GEMINI_API_KEY=sua_chave_aqui`. O arquivo `.env` é ignorado pelo Git e nunca deve ser versionado.

## Execução

Com a integração Unreal disponível:

```bat
.venv\Scripts\python.exe run.py
```

Por padrão, a bridge usa a porta WebSocket `39065` e a descoberta UDP usa `39066`. Libere essas portas no firewall somente para redes confiáveis.

### Testes locais

```bat
.venv\Scripts\python.exe local_test_runs\run_text.py
.venv\Scripts\python.exe local_test_runs\run_audio.py
```

## Fontes de contexto

Crie a pasta `fontes/` e adicione arquivos `.txt`, `.md`, `.json`, `.csv`, `.docx` ou `.pdf`. Não versione documentos privados ou arquivos sem permissão de redistribuição.

Os índices e modelos baixados são gerados localmente em `.source_index/` e `.model_cache/` e não são enviados ao Git.

## Testes automatizados

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Dados locais

O projeto pode gerar banco SQLite, históricos, gravações, resultados, caches e logs. Esses caminhos estão no `.gitignore`. Revise sempre `git status` antes de publicar alterações.
