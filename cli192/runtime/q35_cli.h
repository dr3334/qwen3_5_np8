#pragma once
#include "hybrid.h"
#include "vision.h"
#ifdef Q35_CHAIN
#include "chain.h"
#ifdef Q35_FINAL
static constexpr int head_calls=0;
#else
static constexpr int head_calls=1;
#endif
#else
static constexpr int head_calls=4;
#endif
// 限定为 main 的单实例、单图或纯文本、贪心模式。两种静态形状的执行器常驻。
struct Q35Cli {
    Config c;
    VisionInput vision;
    double request_begin=0,request_first=0;
    void begin_prompt(size_t count){
        require(used==0&&count>0&&count<=1024&&width==128,"prompt length or stale cache");
        hint=count;
        request_begin=now();
        vision.encode();
    }
#ifdef Q35_CHAIN
    Chain chain;
#endif
    RuntimeCache cache{c};
    AttentionInputs inputs;
    vector<uint16_t> emb;
    Vec final_w;
    vector<Block> blocks;
    vector<int16_t> logits;
    size_t width=128,used=0,hint=0,steps=0;
    double pre_ms=0,dec_ms=0,pre_api=0,dec_api=0;
    long pre_calls=0,dec_calls=0;
    double prompt_delta=0,prompt_state=0,first_decode=0,first_api=0,ttid=0;
    double prompt_start=0;
    void switch_width(int tokenSize){
        // main 完成首次 argmax 后马上调用 swap_model。计至 ID 已就绪，未含反分词和显示。
        if(width==128&&tokenSize==1&&prompt_start>0){ttid=now()-prompt_start;request_first=now()-request_begin;}
        width=tokenSize;
    }
    float scale=0;
    size_t per_step=0,decode_step=0;
    size_t step_count() const {return width==1?decode_step:per_step;}
#ifdef Q35_SHARED
    vector<string> order;
    ~Q35Cli(){
        // 借用前段的 DMA-BUF，先销毁消费者，最后释放生产者分配的内存。
        for(auto it=order.rbegin();it!=order.rend();++it)graphs.at(*it).ex.reset();
    }
#endif
    explicit Q35Cli(const LlmModelOptions& opt,const LlmRuntimeOptions& rt){
        require(opt.hiddenSize==size_t(c.D)&&opt.numLayer==size_t(c.L)&&opt.cacheSize==1024&&
          opt.promptTokenBatchSize==128&&opt.genTokenBatchSize==1&&opt.modelOutputType==mtk::LLMType::INT16&&
          !c.depth&&c.N==248320,"Q35 YAML");
        require(rt.npLibPath=="./libneuron_adapter.8.so","NP8 path");
        // 图路径来自 YAML。graphs 文件提供相应的形状与 PTQ 尺度。
        map<string,FileSource> files;
        for(int n:{128,1}){
            auto& list=rt.dlaFiles.at(to_string(n)+"t1024c");
            if(!per_step)per_step=list.size();
            if(n==1)decode_step=list.size();
#ifdef Q35_RECURRENT
            chain.recurrent.block_prefill=per_step==1;
            require((per_step==19 || (per_step==1&&list.size()==1))&&list.size()>0&&list.size()<=19,"DLA count");
#else
            require(list.size()==per_step && per_step>0,"DLA count");
#endif
            for(auto& file:list){
                auto key=std::filesystem::path(file.getName()).stem().string();
                require(key.size()>2 && (key[0]=='h'||key[0]=='l'),"text DLA");
#ifdef Q35_RECURRENT
                if(chain.recurrent.block_prefill)
                    require(key==(n==128?BlockPrefill::name:"l0r18_1"),"single graph pair");
                if(n==1 && key.find('r')!=string::npos)chain.recurrent.add(key);
#endif
                files.emplace(key,file);
            }
        }
        require(NeuronAdapterLib::SetCustomLibPath(rt.npLibPath.c_str()),"NP8");
        ifstream manifest("graphs");
        string key;
#ifdef Q35_SHARED
        map<int,Graph*> last,attn;
        int links=0,full_count=0;
#endif
        while(manifest>>key){
            Graph g;
            int ni,no;
            require(bool(manifest>>g.t>>g.d>>g.k>>g.si>>g.so>>g.branch>>ni>>no)&&files.count(key),"manifest");
#ifdef Q35_RECURRENT
            const bool rec=key.find('r')!=string::npos;
            const int max_ports=key==BlockPrefill::name?55:rec?53:12;
#else
            const bool rec=false;
            const int max_ports=12;
#endif
            require(ni>=1&&ni<=max_ports&&no>=1&&no<=max_ports,"IO count");
            g.ins.resize(ni);g.outs.resize(no);
            for(auto& v:g.ins)require(bool(manifest>>v)&&v>0,"input size");
            for(auto& v:g.outs)require(bool(manifest>>v)&&v>0,"output size");
#ifdef Q35_FINAL
            if(key=="l22x_1" || key=="l22x_128"
#ifdef Q35_RECURRENT
               || chain.recurrent.has_head(key) || key==BlockPrefill::name
#endif
            ){
#else
            if(key[0]=='h'){
#endif
                if(scale==0)scale=g.so;
                require(g.so==scale,"LM head INT16 scales");
            }
#ifdef Q35_SHARED
            bool seg=rec||key.find("x_")!=string::npos;
            bool full=seg&&g.ins.size()>=8;
            if(full)++full_count;
            int size=g.t;
            if(seg&&last[size])links++;
            if(full&&attn[size])links+=3;
            g.init(files.at(key),key,seg?last[size]:nullptr,full?attn[size]:nullptr);
            auto inserted=graphs.emplace(key,std::move(g));
            require(inserted.second,"duplicate graph");
            order.push_back(key);
            auto* node=&inserted.first->second;
            if(seg)last[size]=node;
            if(full&&!attn[size])attn[size]=node;
#else
            g.init(files.at(key),key);
            graphs.emplace(key,std::move(g));
#endif
        }
#ifdef Q35_SHARED
#ifdef Q35_RECURRENT
        int residuals=chain.recurrent.block_prefill?0:17+int(decode_step)-(chain.recurrent.layers?1:2);
        if(chain.recurrent.block_prefill)++full_count;
        int masks=3*(full_count-2);
        require(links==residuals+masks,"shared IO count");
        fprintf(stderr,"Q35_SHARED residual=%d mask_rope=%d raw_act=%d\n",residuals,masks,
                chain.recurrent.groups.empty()?0:2*(int(chain.recurrent.groups.size())-1));
#else
        require(links==64,"shared IO count");
        fprintf(stderr,"Q35_SHARED residual=34 mask_rope=30\n");
#endif
#endif
        require(graphs.size()==files.size()&&graphs.size()==per_step+decode_step-head_calls&&scale>0,"graphs");
#ifdef Q35_RECURRENT
        chain.recurrent.validate(decode_step);
        if(chain.recurrent.block_prefill)BlockPrefill::validate(graphs.at(BlockPrefill::name));
#endif
        ifstream e(rt.tokenEmbFile.getName(),ios::binary),w("text.f32",ios::binary);
        emb=readbin<uint16_t>(e,size_t(c.D)*c.N);
        final_w=readbin<float>(w,c.D);
        for(int i=0;i<c.L;i++)blocks.emplace_back(c,i,w);
        require(w.peek()==EOF,"text size");
        vision.init();
        logits.resize(c.N);
        reset();
        fprintf(stderr,"Q35_CLI version=1.9.2 vision=%s graphs=%zu context=1024 head_scale=%.10g vision_graphs=%zu vision_init_ms=%.6f\n",vision.enabled()?"on":"off",graphs.size(),scale,vision.enc.size(),vision.init_ms);
    }
    void reset(){
        if(used)fprintf(stderr,"Q35_STATS prompt=%zu decode=%zu pre_engine_ms=%.6f dec_engine_ms=%.6f pre_usdk_ms=%.6f dec_usdk_ms=%.6f pre_calls=%ld dec_calls=%ld delta_ms=%.6f state_ms=%.6f linear_layers=18 kv_layers=6 valid=%zu clipped=%ld elements=%ld pre_delta_ms=%.6f pre_state_ms=%.6f first_dec_ms=%.6f first_api_ms=%.6f first_id_ms=%.6f\n",hint,steps,pre_ms,dec_ms,pre_api,dec_api,pre_calls,dec_calls,delta_ms,state_ms,used,clipped,elements,prompt_delta,prompt_state,first_decode,first_api,ttid);
        if(used)fprintf(stderr,"Q35_VISION text_tokens=%zu image_tokens=%d vision_calls=%ld vision_ms=%.6f vision_usdk_ms=%.6f rgb_read_ms=%.6f patch_ms=%.6f request_first_ms=%.6f logical=%d cache=%zu input_width=%d input_height=%d input_pixels=%d rgb_bytes=%d patch_count=%d patch_features=%d vision_preprocess_ms=%.6f vision_inference_ms=%.6f\n",
                hint-vision.index,vision.index,vision.vision_calls,vision.vision_ms,vision.usdk_ms,
                vision.read_ms,vision.patch_ms,request_first,vision.logical,used,
                vision.enabled()?256:0,vision.enabled()?256:0,vision.enabled()?65536:0,
                vision.enabled()?196608:0,vision.enabled()?256:0,vision.enabled()?1536:0,
                vision.read_ms+vision.patch_ms,vision.usdk_ms);
#ifdef Q35_RECURRENT
        chain.recurrent.reset();
#endif
        vision.reset();
        request_begin=request_first=0;
        cache.reset();
        prompt_start=prompt_delta=prompt_state=first_decode=first_api=ttid=0;
        delta_ms=state_ms=0;
        clipped=elements=0;
        steps=hint=used=0;
        pre_ms=dec_ms=pre_api=dec_api=0;
        pre_calls=dec_calls=0;
    }
    void* run(const vector<mtk::Tokenizer::TokenType>& ids,mtk::LogitsKind kind){
        double begin=now(),api=compute_ms;
        if(width==128&&used==0)prompt_start=begin;
        long before=calls;
        size_t n=ids.size();
        require(n&&n<=width&&used+n<=1024&&kind!=mtk::LogitsKind::FULL,"Q35 length");
        require(width==128 ? used+n<=hint : used>=hint,"Q35 stage");
        Vec x(n*c.D);
        vector<Position> pos;
        for(size_t i=0;i<n;i++){
            require(ids[i]>=0 && ids[i]<c.N,"token range");
            Position coordinate{};
            bool visual=vision.inject(ids[i],c.image,width==128,x.data()+i*c.D,coordinate);
            pos.push_back(coordinate);
            if(visual)continue;
            for(int j=0;j<c.D;j++){
                uint32_t bits=uint32_t(emb[size_t(ids[i])*c.D+j])<<16;
                memcpy(&x[i*c.D+j],&bits,4);
            }
        }
        cache.check(used);
        if(width==128&&used+n==hint)vision.complete();
        inputs.prepare(c,pos,int(width),int(used));
#ifdef Q35_CHAIN
        chain.run(x,int(n),int(width),blocks,cache,inputs);
#else
        for(auto& block:blocks)block.forward(x,n,int(width),cache,inputs);
#endif
        cache.check(used+n);
        used+=n;
        if(kind==mtk::LogitsKind::LAST){
#ifdef Q35_FINAL
#ifdef Q35_RECURRENT
            if(width==128 && chain.recurrent.block_prefill){
                Chain::read_head(graphs.at(BlockPrefill::name),49,logits);
            }else if(width==1 && chain.recurrent.layers==18){
                auto& last=graphs.at(chain.recurrent.groups.back().name);
                chain.recurrent.read_head(last,logits,chain.pool);
            }else
#endif
            Chain::read_head(graphs.at("l22x_"+to_string(width)),3,logits);
#else
            Vec last(x.end()-c.D,x.end());
            rms(last.data(),c.D,final_w,c.eps);
            // 四片量化比例一致，直接返回真实 INT16 logits，由原版 main 求 argmax。
#ifdef Q35_CHAIN
            Chain::head(last,logits);
#else
            for(int i=0;i<c.N;i+=65536){
                auto& head=graphs.at("h"+to_string(i/65536)+"_1");
                require(head.k==min(65536,c.N-i),"vocab");
                head.run(last,1,logits.data()+i);
            }
#endif
#endif
        }
        require(size_t(calls-before)==step_count()-(kind==mtk::LogitsKind::LAST?0:head_calls),"uSDK calls");
        if(width==128){prompt_delta=delta_ms;prompt_state=state_ms;}
        else if(steps==0){first_decode=now()-begin;first_api=compute_ms-api;}
        if(width==128){pre_ms+=now()-begin;pre_api+=compute_ms-api;pre_calls+=calls-before;}
        else{++steps;dec_ms+=now()-begin;dec_api+=compute_ms-api;dec_calls+=calls-before;}
        if(kind==mtk::LogitsKind::LAST){
            const auto dump=VisionInput::env("Q35_DUMP_LOGITS");
            if(!dump.empty()){
                ofstream f(dump+"."+to_string(steps),ios::binary);
                f.write(reinterpret_cast<const char*>(logits.data()),logits.size()*2);
                require(f.good(),"diagnostic logits");
            }
        }
        return kind==mtk::LogitsKind::LAST ? logits.data():nullptr;
    }
};
static Q35Cli* q35=nullptr;
