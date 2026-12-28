'use strict';

const REPO = 'https://github.com/benmaster82/Pithos';
// The models, as in models.tsv. big is the engine's default (no -m needed). The picker groups them by
// tier (the GB of RAM they need), in this order; role is their line in the list, tag an optional label.
// decision and embedding models get their own last step and interface panels (no chat).
const MODELS = {
  big:{id:'lfm2.5-24b',name:'LFM2.5-24B-A2B',file:'LFM2.5-24B-A2B-Q4_K_M.gguf',tier:16,role:'The reference · MoE',
    url:'https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-GGUF/resolve/0912d33141f77e10705345a6732bfd83f0252fdc/LFM2.5-24B-A2B-Q4_K_M.gguf',
    hash:'d3334405b96228eb9908cdebb5c6194908f2da64282bda852afc3a3910c64e7d',
    download:'14.5 GB',ram:'16',gpu:'12–22 tok/s',gpuBench:'benchmark 25–33',cpu:'5–8 tok/s',cpuBench:'benchmark 16.5',
    disk:'At least 15 GB free for the model',diskDetail:'About 14.5 GB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'24 billion parameters, about 2 billion active per token. The deepest answers; runs from disk when RAM is short.'},
  mid:{id:'lfm2.5-8b',name:'LFM2.5-8B-A1B',file:'LFM2.5-8B-A1B-Q4_K_M.gguf',tier:8,role:'Fast on the CPU · MoE',
    url:'https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/49c14831707011e64d70b2ebd8462ba08d608434/LFM2.5-8B-A1B-Q4_K_M.gguf',
    hash:'4923ec14f06b968b74d663e5949867d2d9c3bf13a20b8be1a9f9af39989b2bb0',
    download:'5.2 GB',ram:'8',gpu:'~50 tok/s',cpu:'~25 tok/s',
    disk:'At least 6 GB free for the model',diskDetail:'About 5.2 GB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'8.3 billion parameters, 1.5 billion active per token. A larger model that fits in 8 GB of RAM and stays fast on the CPU alone.'},
  small:{id:'lfm3-1.7b',name:'LFM3-1.7B',file:'LFM3-1.7B-Q4_K_M.gguf',tier:4,role:'Small and fast · dense',
    url:'https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/bad5729bba61d076fff20d2548e62526665af215/LFM3-1.7B-Q4_K_M.gguf',
    hash:'3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4',
    download:'1.1 GB',ram:'4',gpu:'~83 tok/s',cpu:'~25 tok/s',
    disk:'At least 2 GB free for the model',diskDetail:'About 1.1 GB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'1.7 billion parameters with sliding-window attention. Quick answers on modest hardware; the whole model fits in a 4 GB GPU.'},
  tiny:{id:'lfm2.5-1.2b',name:'LFM2.5-1.2B-Instruct',file:'LFM2.5-1.2B-Instruct-Q4_K_M.gguf',tier:2,role:'Answers directly · dense',tag:'experimental',
    url:'https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/8ed288026e23958ad9dfa92d53ed773a8eee7125/LFM2.5-1.2B-Instruct-Q4_K_M.gguf',
    hash:'b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5',
    download:'731 MB',ram:'2',gpu:'~125 tok/s',cpu:'~40 tok/s',
    disk:'At least 1 GB free for the model',diskDetail:'About 731 MB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'1.2 billion parameters, dense (experimental): short, direct answers on a computer with little memory; the whole model fits in a 2 GB GPU.'},
  tinyThink:{id:'lfm2.5-1.2b-thinking',name:'LFM2.5-1.2B-Thinking',file:'LFM2.5-1.2B-Thinking-Q4_K_M.gguf',tier:2,role:'Reasons first · dense',tag:'experimental',
    url:'https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-GGUF/resolve/b71945805f7d4d87dabd73e26098d44bcad6c35f/LFM2.5-1.2B-Thinking-Q4_K_M.gguf',
    hash:'4a1e1824f71091f368137b6966094461019f6af3a5aadd96033bee59fc9eaeea',
    download:'731 MB',ram:'2',gpu:'~125 tok/s',cpu:'~35 tok/s',
    disk:'At least 1 GB free for the model',diskDetail:'About 731 MB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'The same 1.2 billion parameters, trained to reason before it answers (experimental): it opens its thinking by itself, so answers take longer and come out better on problems.'},
  t350:{id:'lfm2.5-350m',name:'LFM2.5-350M',file:'LFM2.5-350M-Q4_K_M.gguf',tier:2,role:'Tiny · dense',tag:'experimental',
    url:'https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/resolve/657e078c94084481950a2d555a941481f715536b/LFM2.5-350M-Q4_K_M.gguf',
    hash:'7e6f72643caafc9a68256686638c4d7916f2cec76d1df478d4c3ddcd95a6aed4',
    download:'229 MB',ram:'1',gpu:'~235 tok/s',cpu:'~125 tok/s',
    disk:'At least 300 MB free for the model',diskDetail:'About 229 MB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'350 million parameters (experimental): very short answers and simple tasks, such as classifying or rewriting a line, on almost any computer.'},
  t230:{id:'lfm2.5-230m',name:'LFM2.5-230M',file:'LFM2.5-230M-Q4_K_M.gguf',tier:2,role:'The smallest · dense',tag:'experimental',
    url:'https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/resolve/03502067c64ce32ac4fe87b0cec0310a1a13d3e9/LFM2.5-230M-Q4_K_M.gguf',
    hash:'7bbd90384d3deffe4c646ec9643b212802d32d4ce417c90a1ec9282100650062',
    download:'153 MB',ram:'1',gpu:'~320 tok/s',cpu:'~150 tok/s',
    disk:'At least 200 MB free for the model',diskDetail:'About 153 MB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'230 million parameters, the smallest Liquid chat model (experimental): the fastest answers, for simple questions and for trying Pithos with a quick download.'},
  embed:{id:'lfm2.5-embedding',name:'LFM2.5-Embedding-350M',file:'LFM2.5-Embedding-350M-F16.gguf',tier:2,role:'Vectors for search',embedding:true,
    url:'https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M-GGUF/resolve/a80de9c5b941d429104f0038292a0ef5a860e486/LFM2.5-Embedding-350M-F16.gguf',
    hash:'da715f5bbe2a91dd518ba92912ad3502bf6a06ecad1397a12719e4359743dc54',
    download:'711 MB',ram:'2',gpu:'CPU only',gpuBench:'the model runs on the CPU',cpu:'0.05 s',cpuBench:'a query; 2.2–2.4 s a 434-token passage',
    disk:'At least 1 GB free for the model',diskDetail:'About 711 MB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'Not a chat: it turns a text into 1,024 numbers for semantic search and RAG, in 11 languages, with the same vectors as Liquid\'s own code. Use it from your code through /v1/embeddings.'},
  audio:{id:'lfm3-audio-2b',name:'LFM3-Audio-2B',file:'LFM3-Audio-2B-Q4_K_M.gguf',tier:4,role:'Hears and speaks',tag:'experimental',
    url:'https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/39670cb5c42e9c4bfe046519ba7ffbe47f9552ad/LFM3-Audio-2B-Q4_K_M.gguf',
    hash:'9a773289bd321ed879cd3a76545f6aca506e403851a45fb315420aee45625be2',
    projector:{kind:'audio',file:'mmproj-LFM3-Audio-2B-Q4_K_M.gguf',download:'172 MB',
      url:'https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/39670cb5c42e9c4bfe046519ba7ffbe47f9552ad/mmproj-LFM3-Audio-2B-Q4_K_M.gguf',
      hash:'1a3a895160aad17c1f52117a6ee4cea8e68988651ea5a33c5b990539e8eae81d'},
    page:'/talk',pageNote:' Voice conversations: http://127.0.0.1:8080/talk (the browser asks for the microphone).',
    download:'1.3 GB',ram:'4',gpu:'3.7× real time',cpu:'1.5× real time',cpuBench:'speech output',
    disk:'At least 2 GB free for the model',diskDetail:'About 1.3 GB to download: the model and its audio projector. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'LFM3 with ears and a voice (experimental): transcription and translation in 18 languages, speech output, and voice conversations on the /talk page.'},
  omni:{id:'lfm3-omni-2b',name:'LFM3-Omni-2B',file:'LFM3-Omni-2B-Q4_K_M.gguf',tier:4,role:'Sees, hears and speaks',tag:'experimental',
    url:'https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/d508b88f08a5b4286f2d2805a6a8d69a0ff44c72/LFM3-Omni-2B-Q4_K_M.gguf',
    hash:'9f8d30e9d4fd7a9349d586e077988229b3ca0a0e4ad730897563d1eccc9893e2',
    projector:{kind:'vision and audio',file:'mmproj-LFM3-Omni-2B-F16.gguf',download:'950 MB',
      url:'https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/d508b88f08a5b4286f2d2805a6a8d69a0ff44c72/mmproj-LFM3-Omni-2B-F16.gguf',
      hash:'361bc95192c7d9156b566fcd4e48930363b78218e493fb1be607456bd51586e3'},
    page:'/talk',pageNote:' Attach pictures and videos in the chat; voice conversations in 18 languages: http://127.0.0.1:8080/talk.',
    download:'2.0 GB',ram:'4',gpu:'58–77 tok/s',cpu:'22–24 tok/s',
    disk:'At least 3 GB free for the model',diskDetail:'About 2.0 GB to download: the model and its vision and audio projector. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'LFM3-Audio with eyes (experimental): it reads pictures, videos and speech, and answers in text or in its own voice in 18 languages, Italian included, calling tools while it talks.'},
  d1:{id:'d1-2b',name:'d1-2B',file:'d1-2B-Q4_K_M.gguf',tier:4,role:'Decisions · typed answers',tag:'experimental',decision:true,
    url:'https://huggingface.co/LiquidAI/d1-2B-GGUF/resolve/4a181094d1b6addfaa3a0956f78e7ab2aa406a0c/d1-2B-Q4_K_M.gguf',
    hash:'adca5789ad30ae6027e8e936749bb9f19673097492ab26fa1c5b69643ca50b4b',
    projector:{kind:'vision',file:'mmproj-d1-2B-F16.gguf',download:'379 MB',
      url:'https://huggingface.co/LiquidAI/d1-2B-GGUF/resolve/4a181094d1b6addfaa3a0956f78e7ab2aa406a0c/mmproj-d1-2B-F16.gguf',
      hash:'c54d0c0cc66c7e5b6b516204cab556e41d1da9e9cd970245a57d7b509af68ab3'},
    page:'/decide',pageNote:' Ask questions on http://127.0.0.1:8080/decide; a decision model does not chat.',
    download:'1.5 GB',ram:'4',gpu:'1.3 s',gpuBench:'9 questions, 421 tokens',cpu:'3.8 s',cpuBench:'the same request',
    disk:'At least 2 GB free for the model',diskDetail:'About 1.5 GB to download: the model and its vision projector. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'A decision model, not a chat (experimental): it reads a text, a JSON record, a photo or a video and answers typed questions in one pass, each with the probability of every answer. Try it on the /decide page.'},
  d1omni:{id:'d1-omni-2b',name:'d1-Omni-2B',file:'d1-Omni-2B-Q8_0.gguf',tier:4,role:'Decisions · also about recordings',tag:'experimental',decision:true,
    url:'https://huggingface.co/LiquidAI/d1-Omni-2B-GGUF/resolve/7caa4b216831f7bc2db635f1a8e996c4b0e2d2d7/d1-Omni-2B-Q8_0.gguf',
    hash:'a8c0c2ecddd5276b3301c1065f0a65b6146ac237864e6efdf778d70815160d53',
    modelDownload:'1.8 GB',
    projector:{kind:'vision and audio',file:'mmproj-d1-Omni-2B-F16.gguf',download:'610 MB',
      url:'https://huggingface.co/LiquidAI/d1-Omni-2B-GGUF/resolve/7caa4b216831f7bc2db635f1a8e996c4b0e2d2d7/mmproj-d1-Omni-2B-F16.gguf',
      hash:'ffc2468cac34eef9a3753ec56aab9de5b5a296b785bed778a0501539117e5967'},
    page:'/decide',pageNote:' Ask questions on http://127.0.0.1:8080/decide, also about a recording or out loud; a decision model does not chat.',
    download:'2.5 GB',ram:'4',gpu:'1.2 s',gpuBench:'an 11 s recording, 3 questions',cpu:'5.1 s',cpuBench:'the same request',
    disk:'At least 3 GB free for the model',diskDetail:'About 2.5 GB to download: the model and its vision and audio projector. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'d1-2B with ears (experimental): the same typed answers with probabilities, also about recordings, and to questions spoken instead of written. Without recordings, d1-2B stays the better choice.'},
  qwen:{id:'qwen3.6-35b',name:'Qwen3.6-35B-A3B',file:'Qwen3.6-35B-A3B-Q4_K_M.gguf',tier:16,role:'The largest · MoE',tag:'experimental',
    url:'https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a/Qwen3.6-35B-A3B-Q4_K_M.gguf',
    hash:'f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8',
    download:'20.5 GB',ram:'16',gpu:'10–13 tok/s',gpuBench:'benchmark 22',cpu:'5–7 tok/s',cpuBench:'benchmark 8.5',
    disk:'At least 21 GB free for the model',diskDetail:'About 20.5 GB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'35 billion parameters, about 3 billion active per token, with Gated DeltaNet layers (experimental). The largest: it reasons and calls tools, runs from disk when RAM is short, and is at its best with a GPU.'},
  qwen4:{id:'qwen4-35b',name:'Qwen4-35B-A3B',file:'Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf',tier:16,role:'The newest Qwen · MoE',tag:'experimental',
    url:'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf',
    hash:'514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295',
    part2:{file:'Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf',download:'11.5 GB',
      url:'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf',
      hash:'419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4'},
    download:'23.4 GB',ram:'16',gpu:'~19 tok/s',gpuBench:'benchmark 19',cpu:'~7 tok/s',cpuBench:'benchmark 7.6',
    disk:'At least 24 GB free for the model',diskDetail:'About 23.4 GB to download in two files: the model and its n-gram table. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'Qwen\'s newest model, 35 billion parameters and about 3 billion active (experimental): hyper-connections, n-gram embeddings read from a table on disk, and sparse attention past 2,048 tokens. It reasons and calls tools; best with a GPU.'},
  inkling:{id:'inkling-2-mini',name:'Inkling 2 Mini',file:'Inkling-2-Mini-UD-IQ3_XXS.gguf',tier:16,role:'Looped MoE · coding and agents',tag:'experimental',
    saved:'Inkling-2-Mini-UD-IQ3_XXS.gguf_file',
    url:'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Mainline_Support/Inkling-2-Mini-UD-IQ3_XXS.gguf_file',
    hash:'fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657',
    download:'11.7 GB',ram:'16',gpu:'~10 tok/s',cpu:'~4.7 tok/s',
    disk:'At least 12 GB free for the model',diskDetail:'About 11.7 GB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'26 billion parameters in a looped transformer: the middle 12 of its 24 layers run three times, 48 per token (experimental). Strong at coding and agents for its size; this 3-bit file fits in 16 GB of RAM (the 4-bit IQ4_XS and Q4_K_M files run too).'},
  inklingSmall:{id:'inkling-2-mini-iq1m',name:'Inkling 2 Mini',file:'Inkling-2-Mini-UD-IQ1_M.gguf',tier:12,role:'Looped MoE · the smallest file',tag:'experimental',
    saved:'Inkling-2-Mini-UD-IQ1_M.gguf_file',
    url:'https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Mainline_Support/Inkling-2-Mini-UD-IQ1_M.gguf_file',
    hash:'af7b45e1c0097fb2602d4c69abf72a009cad78e54201da2265853f5ef11a514a',
    download:'8.0 GB',ram:'12',gpu:'~10.5 tok/s',cpu:'~5.6 tok/s',
    disk:'At least 9 GB free for the model',diskDetail:'About 8.0 GB to download. Allow extra room for the compiler and, if used, Ubuntu.',
    blurb:'Inkling 2 Mini in Unsloth\'s smallest file, 1–2 bits per weight (experimental): it fits in 12 GB of RAM and is a little faster than the 3-bit file, at a lower quality.'}
};
// " -m models/FILE" for a model that is not the engine's default
const modelArg = (m, windows) => m === MODELS.big ? '' : windows ? ` -m models\\${m.file}` : ` -m models/${m.file}`;
const downloadFlag = m => m === MODELS.big ? '--download-model' : `--download-model=${m.id}`;
const talkNote = m => m.pageNote || '';
const icon = name => `<svg class="icon" aria-hidden="true"><use href="#i-${name}"/></svg>`;
const escapeHTML = value => value.replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const external = (url, label) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${label} ${icon('external')}</a>`;
const commandBlock = (command, context, id = 'guide-code') => `<div class="code-block"><div class="code-block-header"><span>${context}</span><button class="copy-button" data-copy-target="${id}" aria-label="Copy commands: ${context}">${icon('copy')} Copy</button></div><pre><code id="${id}">${escapeHTML(command)}</code></pre></div>`;
const note = content => `<div class="step-note">${icon('check')}<div>${content}</div></div>`;

// The last step of the guide for an embedding model: a first vector instead of a chat
const embedStep = (m, binary, context) => ({title:'Turn your first text into a vector.', label:'03 / FIRST VECTOR',
  description:'<p>From the project folder, run this command. It prints the vector of the text, 1,024 numbers, as a JSON array.</p><p>Start a question with <code>query: </code> and a passage with <code>document: </code>, as the model was trained.</p>',
  command:`${binary}${modelArg(m, binary.endsWith('.exe'))} --embed "query: What is the capital of France?"`, context,
  note:'For your applications, start it with --server instead: OpenAI\'s POST /v1/embeddings at http://127.0.0.1:8080/v1, as in the search example further down. The model runs on the CPU.'});
const withEmbedStep = (m, guide) => {
  if (!m.embedding) return guide;
  guide.windows.steps[2] = embedStep(m, '.\\build\\pithos.exe', 'PowerShell · inside Pithos-main');
  guide.linux.steps[2] = embedStep(m, './build/pithos', 'Linux terminal · inside Pithos');
  guide.wsl.steps[2] = embedStep(m, './build/pithos', 'Ubuntu terminal · inside Pithos');
  return guide;
};

const buildGuide = m => withEmbedStep(m, {
  windows: {
    caption: 'Windows x64 · native build, no WSL required',
    steps: [
      {title:'Prepare Windows. Just once.', label:'01 / THE COMPILER',
        description:`<p>Pithos runs directly on Windows. To build it, install ${external('https://www.msys2.org/', 'MSYS2')} in the default folder <code>C:\\msys64</code>.</p><p>Open <strong>MSYS2 UCRT64</strong> from the Start menu and paste this command. Press Enter if asked to confirm.</p>`,
        command:'pacman -S mingw-w64-ucrt-x86_64-gcc', context:'MSYS2 UCRT64 · not PowerShell',
        note:'Already have MSYS2 GCC or Visual Studio/Build Tools MSVC? Skip to step 2. WSL2 is not needed.'},
      {title:'Set up Pithos and its model.', label:'02 / PROGRAM + MODEL',
        description:`<p><strong>1.</strong> Download and extract the project ZIP. Open <strong>Pithos-main</strong>, type <code>powershell</code> in the address bar, and press Enter.</p><p><strong>2.</strong> Run the commands below. Then download the model${m.saved?`, rename <strong>${m.saved}</strong> to <strong>${m.file}</strong>,`:''} and move <strong>${m.file}</strong>${m.projector?` and its ${m.projector.kind} projector <strong>${m.projector.file}</strong>`:''}${m.part2?` and its second file <strong>${m.part2.file}</strong>`:''} into the <strong>models</strong> folder you just created.</p>`,
        command:'.\\build.cmd\nNew-Item -ItemType Directory -Force models', context:'PowerShell · inside Pithos-main',
        actions:[{url:`${REPO}/archive/refs/heads/main.zip`,label:'Project · ZIP'},
          {url:m.url,label:m.part2?'Model · file 1 · 11.9 GB':`Model · about ${m.projector?m.modelDownload||'1.1 GB':m.download}`},
          ...(m.projector?[{url:m.projector.url,label:`${m.projector.kind[0].toUpperCase()+m.projector.kind.slice(1)} projector · ${m.projector.download}`}]:[]),
          ...(m.part2?[{url:m.part2.url,label:`Model · file 2 · ${m.part2.download}`}]:[])],
        note:'Wait for “ok: build\\pithos.exe”. Use the exact GGUF model listed here; other files may not be compatible. The download can take a while.', checkHash:true},
      {title:'Open your first chat.', label:'03 / ALMOST THERE',
        description:'<p>Stay in the project folder in PowerShell. Start Pithos with this command and <strong>keep the terminal open</strong>.</p><p>When the server is ready, open the local address below in your browser.</p>',
        command:`.\\build\\pithos.exe${modelArg(m, true)} --server`, context:'PowerShell · inside Pithos-main', localLink:true,
        note:`A compatible GPU is used automatically; add --cpu to stay on the CPU.${talkNote(m)} Press Ctrl+C to stop the program. To open it tomorrow, repeat just this step.`}
    ]
  },
  linux: {
    caption:'Ubuntu / Debian · guided build and download',
    steps:[
      {title:'Open a terminal. Set up Git.',label:'01 / THE STARTING POINT',
        description:`<p>On <strong>Ubuntu or Debian</strong>, open a terminal and paste the commands below. Git downloads the project.</p><p>On Fedora, Arch, or openSUSE, install Git using your package manager, then continue to step 2. ${external(`${REPO}#building`, 'See the README')}.</p>`,
        command:'sudo apt update\nsudo apt install -y git',context:'Linux terminal · Ubuntu / Debian',
        note:'Your sudo password does not show any characters as you type. That is normal. Type it and press Enter.'},
      {title:'One command sets up the engine.',label:'02 / PROGRAM + MODEL',
        description:'<p>Download the project, enter its folder, and run the script. It checks prerequisites and asks before installing missing packages.</p><p>The model is downloaded and verified automatically. <strong>Keep the terminal open</strong> until the process finishes.</p>',
        command:`git clone ${REPO}.git\ncd Pithos\nbash build.sh ${downloadFlag(m)}`,context:'Linux terminal',
        note:`The model is about ${m.download}. If the download stops, run “bash build.sh ${downloadFlag(m)}” again from the Pithos folder. Do not run the script with sudo.`},
      {title:'Your chat is one step away.',label:'03 / OPEN PANDORA',
        description:'<p>Run this command from the Pithos folder. It starts the local server. <strong>Keep the terminal open</strong> and open the address in your browser.</p>',
        command:`./build/pithos${modelArg(m, false)} --server`,context:'Linux terminal · inside Pithos',localLink:true,
        note:`The chat runs on your computer; a compatible GPU is used automatically (--cpu stays on the CPU).${talkNote(m)} Press Ctrl+C to stop it. Next time, repeat only this step.`}
    ]
  },
  wsl:{
    caption:'Windows alternative · Ubuntu through WSL2',
    steps:[
      {title:'Set up Ubuntu inside Windows.',label:'01 / ONLY IF YOU CHOOSE WSL2',
        description:`<p>This route is <strong>optional</strong>. Native Windows does not require WSL. To use Ubuntu, open <strong>PowerShell as administrator</strong> and run this command.</p><p>Restart if prompted, open <strong>Ubuntu</strong> from the Start menu, and create a Linux username and password. ${external('https://learn.microsoft.com/en-us/windows/wsl/install', 'Microsoft guide')}.</p>`,
        command:'wsl --install -d Ubuntu',context:'PowerShell · as administrator',
        note:'For the next steps, use the Ubuntu terminal, not PowerShell. Under WSL, Ubuntu receives only part of your PC memory.'},
      {title:'Switch to the Ubuntu terminal.',label:'02 / PROGRAM + MODEL',
        description:'<p>Open <strong>Ubuntu</strong> from the Start menu and paste these commands. The script builds Pithos, offers to install missing prerequisites, and downloads the verified model.</p>',
        command:`sudo apt update\nsudo apt install -y git\n\ngit clone ${REPO}.git\ncd Pithos\nbash build.sh ${downloadFlag(m)}`,context:'Ubuntu terminal · not PowerShell',
        note:`The download is about ${m.download}. If interrupted, run “bash build.sh ${downloadFlag(m)}” again from the Pithos folder. Your Linux password is not displayed as you type.`},
      {title:'Open your Windows browser.',label:'03 / OPEN PANDORA',
        description:'<p>Start the server from the Pithos folder in the Ubuntu terminal. Open the local address in your usual <strong>Windows browser</strong>. Keep Ubuntu open.</p>',
        command:`./build/pithos${modelArg(m, false)} --server --cpu`,context:'Ubuntu terminal · inside Pithos',localLink:true,
        note:`This guide uses the CPU. OpenCL GPU acceleration in WSL was not verified.${talkNote(m)} Press Ctrl+C in the Ubuntu terminal to stop the program.`}
    ]
  }
});

const detectedOS = /win/i.test(navigator.userAgentData?.platform || navigator.platform || '') ? 'windows' : 'linux';
let state = {os:detectedOS,step:0,model:'big',done:{windows:[],linux:[],wsl:[]}};
try {
  const saved = JSON.parse(localStorage.getItem('pithos-guide-v1'));
  if (saved && ['windows','linux','wsl'].includes(saved.os)) {
    state.os=saved.os;
    if (Object.hasOwn(MODELS,saved.model)) state.model=saved.model;
    state.step=Number.isInteger(saved.step) && saved.step>=0 && saved.step<=2 ? saved.step : 0;
    for(const os of ['windows','linux','wsl']) state.done[os]=Array.isArray(saved.done?.[os]) ? [...new Set(saved.done[os].filter(n=>Number.isInteger(n)&&n>=0&&n<=2))] : [];
  }
} catch { /* Storage is optional; the guide works without it. */ }
let activeMode='browser';
const saveState=()=>{try{localStorage.setItem('pithos-guide-v1',JSON.stringify(state));}catch{}};

// The SHA-256 check of the downloaded files (the model, its projector or its second file if it has one)
const hashCheck = m => {
  const files=[m,...(m.projector?[m.projector]:[]),...(m.part2?[m.part2]:[])];
  const command=files.map(f=>`(Get-FileHash .\\models\\${f.file} -Algorithm SHA256).Hash`).join('\n');
  const expected=files.map(f=>`<code>${f.hash.toUpperCase()}</code>`).join('');
  return `<details class="model-check"><summary>How to verify the downloaded ${files.length>1?'files':'model'}</summary><p>Run ${files.length>1?'these commands':'this command'} from the project folder. The result must match the expected ${files.length>1?'values, in the same order':'value'} below.</p>${commandBlock(command,'PowerShell','hash-code')}<p>Expected SHA-256:</p>${expected}</details>`;
};

function renderGuide() {
  const model=MODELS[state.model], guide=buildGuide(model);
  const step=guide[state.os].steps[state.step];
  document.querySelectorAll('[data-os]').forEach(button=>{
    const selected=button.dataset.os===state.os;
    button.setAttribute('aria-selected',String(selected));button.tabIndex=selected?0:-1;
  });
  document.querySelector('#os-caption').textContent=guide[state.os].caption;
  document.querySelector('#guide-progress').textContent=state.done[state.os].length===3 ? 'All 3 steps complete' : `Step ${state.step+1} of 3`;
  document.querySelectorAll('[data-step]').forEach(button=>{
    const index=Number(button.dataset.step);
    if(index===state.step)button.setAttribute('aria-current','step');else button.removeAttribute('aria-current');
    const done=state.done[state.os].includes(index);button.classList.toggle('is-complete',done);
    button.querySelector('span').textContent=done?'✓':String(index+1);
  });
  const panel=document.querySelector('#guide-panel');
  panel.setAttribute('aria-labelledby',`os-${state.os}`);
  panel.innerHTML=`<span class="step-label">${step.label}</span><h3 class="step-title" tabindex="-1">${step.title}</h3><div class="step-description">${step.description}</div>${step.actions?`<div class="step-actions">${step.actions.map(action=>external(action.url,action.label)).join('')}</div>`:''}${commandBlock(step.command,step.context)}${step.localLink?`<div class="step-actions"><a href="http://127.0.0.1:8080${model.decision?model.page:''}" target="_blank" rel="noopener noreferrer">${model.decision?'Open the /decide page on your PC':'Open the chat on your PC'} ${icon('external')}</a></div>`:''}${note(step.note)}${step.checkHash?hashCheck(model):''}${state.step===2&&state.done[state.os].includes(2)?(model.embedding?'<div class="guide-finished"><strong>A vector printed? The engine is ready.</strong>Start it with --server and send your texts to /v1/embeddings. No new download is needed.</div>':'<div class="guide-finished"><strong>Chat open? Enjoy your workspace!</strong>Next time, just start Pithos from its folder. No new download is needed.</div>'):''}`;
  document.querySelector('#guide-back').disabled=state.step===0;
  document.querySelector('#guide-next').innerHTML=(state.step===2?(model.embedding?'I have my first vector':'I have opened the chat'):'I have completed this step')+icon(state.step===2?'check':'arrow');
  saveState();
  renderModel();
  renderMode();
}

// The model picker at the top: figures, requirements and every command on the page follow it.
function renderModel() {
  const m=MODELS[state.model];
  document.querySelectorAll('[data-tier]').forEach(button=>button.setAttribute('aria-pressed',String(Number(button.dataset.tier)===m.tier)));
  const list=document.querySelector('.model-tabs');
  document.querySelector('.tier-more')?.remove();
  list.replaceChildren(...Object.entries(MODELS).filter(([,x])=>x.tier===m.tier).map(([key,x])=>{
    const button=document.createElement('button');
    button.id=`model-${key}`;button.type='button';button.dataset.model=key;
    button.setAttribute('role','tab');button.setAttribute('aria-controls','model-card');
    const selected=key===state.model;button.setAttribute('aria-selected',String(selected));button.tabIndex=selected?0:-1;
    button.innerHTML=`<strong>${x.name}</strong><span>${x.role}</span>${x.tag?`<em>${x.tag}</em>`:''}`;
    button.addEventListener('click',()=>{state.model=key;renderGuide();});
    return button;
  }));
  // more memory runs the smaller models too: a link to the tier below
  const below=[2,4,8,12,16].filter(t=>t<m.tier);
  if(below.length){
    const more=document.createElement('button');
    more.type='button';more.className='tier-more';
    const sizes=below.reverse().map(t=>`${t} GB`);
    more.textContent=`Also runs here: the ${sizes.length>1?`${sizes.slice(0,-1).join(', ')} and ${sizes.at(-1)}`:sizes[0]} models →`;
    more.addEventListener('click',()=>document.querySelector(`[data-tier="${below[0]}"]`).click());
    list.after(more);
  }
  document.querySelector('#model-card').setAttribute('aria-labelledby',`model-${state.model}`);
  document.querySelector('#model-size').textContent=m.download;
  document.querySelector('#model-ram').textContent=`${m.ram} GB`;
  const gpu=document.querySelector('#model-gpu');gpu.textContent=m.gpu;
  if(m.gpuBench){const small=document.createElement('small');small.textContent=m.gpuBench;gpu.append(small);}
  const cpu=document.querySelector('#model-cpu');cpu.textContent=m.cpu;
  if(m.cpuBench){const small=document.createElement('small');small.textContent=m.cpuBench;cpu.append(small);}
  document.querySelector('#model-blurb').textContent=m.blurb;
  document.querySelector('#req-ram').firstChild.nodeValue=m.ram;
  document.querySelector('#req-disk').textContent=m.disk;
  document.querySelector('#req-disk-detail').textContent=m.diskDetail;
  document.querySelector('#guide-model-name').textContent=m.name;
}

const SHOTS={
  pandora:{src:'assets/pandora-dark.png',width:1280,height:1075,label:'PANDORA / ACTUAL INTERFACE',
    alt:'Actual Pandora interface: a conversation with tools for running commands and viewing their results.',
    title:'An engine.<br><em>And a place to work.</em>',
    text:'Pandora is the web interface included with Pithos. Open your conversations in the browser, and see the tools and their results when using agent mode.'},
  terminal:{src:'assets/pithos-banner.png',width:892,height:479,label:'TERMINAL / ACTUAL STARTUP BANNER',
    alt:'The Pithos terminal agent starting up: the white Pandora mark beside the Pithos name and version, the detected system, the folder and the agent mode.',
    title:'An engine.<br><em>And a terminal that works.</em>',
    text:'The terminal agent opens with this banner, then runs commands, edits files, and checks its own work. In safe mode it asks before every action, and it detects Windows or Linux to use the right shell syntax.'},
  decide:{src:'decide-page.png',width:1920,height:1290,label:'/DECIDE / ACTUAL INTERFACE',
    alt:'The /decide page: a support message as the state, its questions, and the answers with probability bars.',
    title:'An engine.<br><em>And answers you can weigh.</em>',
    text:'The /decide page comes with the server: write a state, drop a picture, add typed questions, and read each answer with its probability, the values found marked in the text and the boxes drawn on the photo.'}
};

function renderMode() {
  const windows=state.os==='windows';
  const binary=(windows?'.\\build\\pithos.exe':'./build/pithos')+modelArg(MODELS[state.model],windows);
  const cpu=state.os==='wsl'?' --cpu':''; // GPU acceleration was not verified under WSL
  document.querySelector('#hero-code').textContent=`${binary} --server${cpu}`;
  document.querySelector('#hero-context').textContent=windows?'WINDOWS / NATIVE':state.os==='wsl'?'UBUNTU / WSL2':'LINUX / LOCAL';
  document.querySelector('#hero-prompt').textContent=windows?'PS>':'$';
  const m=MODELS[state.model];
  const config=m.embedding?{
    browser:{title:'No chat: vectors for your code.',description:'An embedding model has no chat page. Start the server and send your texts to /v1/embeddings from your code, as in the search example further down this page.',command:`${binary} --server`,followup:'Endpoint: http://127.0.0.1:8080/v1/embeddings',shot:'terminal'},
    terminal:{title:'One vector, from the command line.',description:'--embed prints the vector of a text as a JSON array: 1,024 numbers of length 1, so the dot product of two vectors is their cosine.',command:`${binary} --embed "query: What is the capital of France?"`,followup:'Start a passage with "document: ".',shot:'terminal'},
    agent:{title:'The agent needs a chat model.',description:`An embedding model gives vectors; it does not write or run commands. Choose a chat model above for the agent, and keep ${m.name} for search.`,command:`${binary} --server`,followup:'Vectors: http://127.0.0.1:8080/v1/embeddings',shot:'terminal'},
    api:{title:'Connect an application to the engine.',description:'OpenAI\'s POST /v1/embeddings: input a string or an array of strings, encoding_format float or base64. Code written for OpenAI\'s Python client works by changing the address.',command:`${binary} --server`,followup:'API base URL: http://127.0.0.1:8080/v1',shot:'terminal'}
  }[activeMode]:m.decision?{
    browser:{title:'Your browser asks the questions.',description:'After setup, start the server and open its /decide page: write a state, add a picture and typed questions, and read every answer with its probability.',command:`${binary} --server${cpu}`,followup:'Then open http://127.0.0.1:8080/decide in your browser.',shot:'decide'},
    terminal:{title:'One request, from the command line.',description:'Write the state and the questions in a JSON file, in Liquid\'s request format; the answers come back as JSON on standard output.',command:`${binary} --decide request.json${cpu}`,followup:'Pictures can be file paths in "images".',shot:'terminal'},
    agent:{title:'The agent needs a chat model.',description:`A decision model answers questions; it does not write or run commands. Choose a chat model above for the agent, and keep ${m.name} for decisions.`,command:`${binary} --server${cpu}`,followup:'Questions: http://127.0.0.1:8080/decide',shot:'terminal'},
    api:{title:'Connect an application to the engine.',description:'POST /v1/systemone: a state (text, JSON or nothing), optional pictures as data URLs, and named questions, in the format of Liquid\'s API and of llama-server. The engine processes one request at a time.',command:`${binary} --server${cpu}`,followup:'Endpoint: http://127.0.0.1:8080/v1/systemone',shot:'decide'}
  }[activeMode]:{
    browser:{title:'Your browser becomes your chat.',description:'After setup, start the server and open the local address. Keep the terminal open while you chat.',command:`${binary} --server${cpu}`,followup:'Then open http://127.0.0.1:8080 in your browser.',shot:'pandora'},
    terminal:{title:'Ask and answer, right in your terminal.',description:'Start a text conversation in the terminal. For a single answer, use -p followed by your question.',command:`${binary}${cpu}`,followup:'Press Ctrl+C to end the session.',shot:'terminal'},
    agent:{title:'Practical help for your projects.',description:'The agent can work with files and commands. In safe mode, you approve actions. For another project, set the model path with -m. The README has examples.',command:`${binary} --agent${cpu}`,followup:'The agent works in the folder where you start it.',shot:'terminal'},
    api:{title:'Connect an application to the engine.',description:`Use /v1/chat/completions or /v1/completions through the local HTTP server.${m.projector?` With ${m.name}, also /v1/audio/transcriptions, /v1/audio/translations and /v1/audio/speech${m===MODELS.omni?', and pictures and videos in the messages':''}.`:''} These are OpenAI-compatible inference endpoints; the engine processes one inference request at a time.`,command:`${binary} --server${cpu}`,followup:'API base URL: http://127.0.0.1:8080/v1',shot:'pandora'}
  }[activeMode];
  document.querySelectorAll('[data-mode]').forEach(button=>{const selected=button.dataset.mode===activeMode;button.classList.toggle('is-selected',selected);button.setAttribute('aria-selected',String(selected));button.tabIndex=selected?0:-1;});
  document.querySelector('#mode-panel').setAttribute('aria-labelledby',`mode-${activeMode}`);
  document.querySelector('#mode-title').textContent=config.title;
  document.querySelector('#mode-description').textContent=config.description;
  document.querySelector('#mode-code').textContent=config.command;
  document.querySelector('#mode-context').textContent=`From the Pithos folder · ${windows?'PowerShell Windows':state.os==='wsl'?'Ubuntu terminal / WSL2':'Linux terminal'}`;
  document.querySelector('#mode-followup').textContent=config.followup;
  const shot=SHOTS[config.shot], img=document.querySelector('#product-shot');
  if(img.getAttribute('src')!==shot.src){
    img.src=shot.src;img.width=shot.width;img.height=shot.height;img.alt=shot.alt;
    document.querySelector('#product-link').href=shot.src;
    document.querySelector('#product-label').textContent=shot.label;
    document.querySelector('#product-title').innerHTML=shot.title;
    document.querySelector('#product-text').textContent=shot.text;
    document.querySelector('#product-card').classList.toggle('is-terminal',config.shot==='terminal');
  }
}

document.querySelectorAll('[data-os]').forEach(button=>button.addEventListener('click',()=>{state.os=button.dataset.os;state.step=0;renderGuide();}));
document.querySelectorAll('[data-step]').forEach(button=>button.addEventListener('click',()=>{state.step=Number(button.dataset.step);renderGuide();}));
document.querySelectorAll('[data-mode]').forEach(button=>button.addEventListener('click',()=>{activeMode=button.dataset.mode;renderMode();}));
document.querySelectorAll('[data-tier]').forEach(button=>button.addEventListener('click',()=>{
  const tier=Number(button.dataset.tier);
  if(MODELS[state.model].tier!==tier){state.model=Object.keys(MODELS).find(key=>MODELS[key].tier===tier);renderGuide();}
}));
document.querySelector('#guide-back').addEventListener('click',()=>{state.step=Math.max(0,state.step-1);renderGuide();});
document.querySelector('#guide-next').addEventListener('click',()=>{if(!state.done[state.os].includes(state.step))state.done[state.os].push(state.step);if(state.step<2)state.step++;renderGuide();document.querySelector('.step-title').focus({preventScroll:true});});

function bindTabKeyboard(container,selector) {
  container.addEventListener('keydown',event=>{
    if(!['ArrowRight','ArrowLeft','Home','End'].includes(event.key))return;
    const tabs=[...container.querySelectorAll(selector)];const index=tabs.indexOf(document.activeElement);
    if(index<0)return;event.preventDefault();
    const next=event.key==='Home'?0:event.key==='End'?tabs.length-1:(index+(event.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;
    tabs[next].click();(tabs[next].id&&container.querySelector(`#${tabs[next].id}`)||tabs[next]).focus();   /* the model list is made again on click */
  });
}
bindTabKeyboard(document.querySelector('.os-tabs'),'[data-os]');
bindTabKeyboard(document.querySelector('.mode-tabs'),'[data-mode]');
bindTabKeyboard(document.querySelector('.model-tabs'),'[data-model]');

let toastTimer;
function toast(message) {const node=document.querySelector('#toast');node.textContent=message;node.classList.add('is-visible');clearTimeout(toastTimer);toastTimer=setTimeout(()=>node.classList.remove('is-visible'),2400);}
async function copyText(value) {
  try {await navigator.clipboard.writeText(value);return true;} catch {
    const input=document.createElement('textarea');input.value=value;input.style.position='fixed';input.style.left='-10000px';input.setAttribute('aria-label','Text to copy');document.body.append(input);input.select();
    let success=false;try{success=document.execCommand('copy');}catch{}input.remove();return success;
  }
}
document.addEventListener('click',async event=>{
  const button=event.target.closest('[data-copy-target]');if(!button)return;
  const target=document.getElementById(button.dataset.copyTarget);if(!target)return;
  const copied=await copyText(target.textContent);toast(copied?'Commands copied. Paste them into the terminal shown.':'Copy unavailable. Select the command and press Ctrl+C.');
  if(copied){const old=button.innerHTML;button.innerHTML=icon('check')+(button.classList.contains('icon-only')?'':' Copied');setTimeout(()=>{button.innerHTML=old;},1800);}
});

const menuButton=document.querySelector('.menu-button');const navigation=document.querySelector('#navigation');
function closeMenu(){menuButton.setAttribute('aria-expanded','false');navigation.classList.remove('is-open');}
menuButton.addEventListener('click',()=>{const open=menuButton.getAttribute('aria-expanded')!=='true';menuButton.setAttribute('aria-expanded',String(open));navigation.classList.toggle('is-open',open);});
navigation.querySelectorAll('a').forEach(link=>link.addEventListener('click',closeMenu));
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&navigation.classList.contains('is-open')){closeMenu();menuButton.focus();}});
if('IntersectionObserver' in window){const observer=new IntersectionObserver(entries=>{entries.forEach(entry=>{if(entry.isIntersecting){navigation.querySelectorAll('a').forEach(link=>{if(link.getAttribute('href')===`#${entry.target.id}`)link.setAttribute('aria-current','location');else link.removeAttribute('aria-current');});}});},{rootMargin:'-20% 0px -55% 0px'});document.querySelectorAll('#project,#architecture,#specifications,#get-started,#mcp,#speech,#faq').forEach(section=>observer.observe(section));}
renderGuide();


// Explanatory architecture controls; they do not configure a local engine.
const executionPaths={
  cpu:{title:'Model execution',cpu:'Tokenization, routing, attention/convolution, and selected experts run through the CPU path.',summary:'CPU-only execution.',detail:'All model compute stays on the CPU. OS-backed paging, read-ahead, and expert prediction help with cold weights.'},
  hybrid:{title:'Schedule and combine',cpu:'CPU batch processing and routing. During hybrid decode, CPU workers compute selected experts that are not resident in VRAM.',summary:'Hybrid execution for the reference MoE model.',detail:'The prompt uses the CPU batch path; on a dedicated GPU with an int8 dot product, its matmuls and the cached experts run on the GPU in 64-token tiles. In single-token generation, the GPU can run dense decode and resident experts while CPU workers process non-resident experts. Contributions are combined before sampling. A dense model such as LFM3 decodes entirely on the GPU.'}
};
function renderExecution(mode){
  const path=executionPaths[mode];
  document.querySelectorAll('[data-execution]').forEach(button=>{const selected=button.dataset.execution===mode;button.setAttribute('aria-selected',String(selected));button.tabIndex=selected?0:-1;});
  document.querySelector('#execution-panel').setAttribute('aria-labelledby',`execution-${mode}`);
  document.querySelector('#runtime-cpu-title').textContent=path.title;
  document.querySelector('#runtime-cpu-text').textContent=path.cpu;
  document.querySelector('#runtime-gpu').hidden=mode!=='hybrid';
  document.querySelector('.engine-core').classList.toggle('is-hybrid',mode==='hybrid');
  document.querySelector('#execution-summary').textContent=path.summary;
  document.querySelector('#execution-detail').textContent=path.detail;
}
document.querySelectorAll('[data-execution]').forEach(button=>button.addEventListener('click',()=>renderExecution(button.dataset.execution)));
bindTabKeyboard(document.querySelector('.execution-tabs'),'[data-execution]');
renderExecution('cpu');
