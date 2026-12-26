"""只在构建目录内给 1.9.2 库接入 Qwen3.5 单实例运行时。"""
import os
from pathlib import Path
src=Path(os.environ['CLI'])/'jni/prebuilt/src/mtk_llm.cpp'
s=src.read_text().replace('#include <memory>','#include <memory>\n#include "q35_cli.h"')
def branch(name,body):
    global s
    marker='LLM_API '+name+'('
    assert s.count(marker)==1,name
    i=s.index('{',s.index(marker))+1
    s=s[:i]+'\n    '+body+s[i:]
branch('mtk_llm_init','''if (runtimeOptions.tokenEmbFile.getName()=="emb.bf16" && modelOptions.hiddenSize==1024) {
        if(q35 || preloadedSharedWeights) return false;
        *runtime=q35=new Q35Cli(modelOptions,runtimeOptions);
        return true;
    }''')
for k,v in {
    'swap_model':'require(tokenSize==128||tokenSize==1,"width"); q35->switch_width(tokenSize); return;',
    'inference_once':'return q35->run(inputTokens,outputKind);',
    'get_token_index':'return q35->used;',
    'hint_num_prompt_tokens':'q35->begin_prompt(count); return;',
    'is_enabled_cache_eviction':'return false;',
    'reset':'q35->reset(); return;',
    'release':'delete q35; q35=nullptr; graphs.clear(); return;'
}.items():branch('mtk_llm_'+k,'if(q35 && runtime==q35){ '+v+' }')
Path('build/mtk_llm.cpp').write_text(s)
