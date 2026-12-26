#pragma once
#include "hybrid.h"
#include <cstdlib>
// 仅支持 Qwen3.5-0.8B，固定单图 RGB 256×256。视觉图不占用语言 KV。
struct VisionInput {
    vector<Graph> enc;
    vector<string> names;
    vector<string> files;
    size_t nextImage=0;
    Vec embedding;
    double init_ms=0,read_ms=0,patch_ms=0,vision_ms=0,usdk_ms=0;
    long vision_calls=0;
    int index=0,logical=0;
    bool inside=false,closed=false;
    static string env(const char* name,const char* def=""){
        auto v=getenv(name);return v?string(v):string(def);
    }
    bool enabled() const {return !enc.empty();}
    ~VisionInput(){
        // 后段借用前段的 DMA 输出，按依赖的逆序释放。
        while(!enc.empty())enc.pop_back();
    }
    void init(){
        const auto mode=env("Q35_VISION","off");
        require(mode=="off"||mode=="on","Q35_VISION on|off");
        if(mode=="off"){
            require(env("Q35_IMAGE").empty()&&env("Q35_IMAGE_LIST").empty(),"image while vision=off");
            return;
        }
        double start=now();
        auto single=env("Q35_IMAGE"),list=env("Q35_IMAGE_LIST");
        require(single.empty()!=list.empty(),"set exactly one of Q35_IMAGE or Q35_IMAGE_LIST");
        if(!list.empty()){
            ifstream input(list);string line;
            while(getline(input,line)){
                if(!line.empty()&&line.back()=='\r')line.pop_back();
                require(!line.empty(),"empty image path");
                files.push_back(line);
            }
            require(!files.empty(),"image list empty or missing");
        }
        ifstream manifest(env("Q35_VISION_MANIFEST","vision.graphs"));
        string tag;
        size_t bytes=256*1536*2;
        while(manifest>>tag){
            Graph g{};
            int ni,no;
            size_t a,z;
            require(tag.size()>1&&tag[0]=='v'&&tag.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_")==string::npos,"vision graph name");
            require(bool(manifest>>g.t>>g.d>>g.k>>g.si>>g.so>>g.branch>>ni>>no>>a>>z),"vision manifest");
            require(ni==1&&no==1&&a==bytes&&g.t==256&&g.d==(enc.empty()?1536:768),"vision input");
            require(z==256*768*2||z==64*1024*2,"vision output");
            if(enc.empty())require(fabsf(g.si-1.f/32767)<1e-10f,"pixel scale");
            g.ins={a};g.outs={z};
#ifdef __ANDROID__
            g.init(FileSource(tag+".dla"),tag,nullptr,nullptr,enc.empty()?nullptr:&enc.back());
#else
            g.init(FileSource{tag},tag);
#endif
            names.push_back(tag);enc.emplace_back(std::move(g));bytes=z;
        }
        require((enc.size()==1||enc.size()==4||enc.size()==14)&&bytes==64*1024*2,"vision graph chain");
        init_ms=now()-start;
    }
    void reset(){
        embedding.clear();index=logical=0;inside=closed=false;
        read_ms=patch_ms=vision_ms=usdk_ms=0;vision_calls=0;
    }
    void encode(){
        if(!enabled())return;
        require(embedding.empty()&&!inside&&!closed,"duplicate vision");
        require(files.empty()||nextImage<files.size(),"image list shorter than prompts");
        string path=files.empty()?env("Q35_IMAGE"):files[nextImage++];
        const double start=now(),api=compute_ms;
        const long before=calls;
        ifstream f(path,ios::binary);
        const auto rgb=readbin<uint8_t>(f,256*256*3);
        require(f.peek()==EOF,"Q35_IMAGE must be 256x256x3 RGB");
        read_ms=now()-start;
        double p=now();
        auto dst=enc[0].in<int16_t>();
        int j=0;
        // 2×2 空间块优先。单帧按时间复制两次，逐通道量化到对称 INT16。
        int16_t lut[256];
        for(int i=0;i<256;i++)lut[i]=int16_t(nearbyintf((i/127.5f-1.f)/enc[0].si));
        for(int i=0;i<256;i++){
            int row=i/32*2+(i%4)/2,col=i/4%8*2+i%2;
            for(int ch=0;ch<3;ch++)for(int t=0;t<2;t++)
                for(int r=0;r<16;r++)for(int a=0;a<16;a++)
                    dst[j++]=lut[rgb[((row*16+r)*256+col*16+a)*3+ch]];
        }
        patch_ms=now()-p;
        // 仅离线对齐时导出真实 DMA 内容。诊断运行不进入吞吐统计。
        const auto trace=env("Q35_DUMP_STAGES");
        auto write_stage=[&](const string& key,const void* ptr,size_t bytes){
            ofstream out(trace+"."+key,ios::binary);
            out.write(static_cast<const char*>(ptr),bytes);
            require(out.good(),"vision stage dump");
        };
        if(!trace.empty())write_stage("pixels",dst,enc[0].ins[0]);
        for(size_t i=0;i<enc.size();i++){
            // 4/14 段在 MT8792 上每条边省一次 384 KiB 拷贝和一份输入缓冲。
#if defined(Q35_SHARED) && defined(__ANDROID__)
            if(i)require(enc[i].in<void>()==enc[i-1].out<void>(),"vision DMA alias");
#else
            if(i)memcpy(enc[i].in<void>(),enc[i-1].out<void>(),enc[i].ins[0]);
#endif
            enc[i].execute();
            if(!trace.empty())write_stage(names[i],enc[i].out<void>(),enc[i].outs[0]);
        }
        auto y=enc.back().out<_Float16>();
        embedding.resize(64*1024);
        // MT8792 DMA 输出 128 KiB。先批量读取再检查，避免对非缓存映射逐个标量访问。
        for(size_t i=0;i<embedding.size();i++)embedding[i]=float(y[i]);
        require(all_of(embedding.begin(),embedding.end(),[](float v){return isfinite(v);}),"vision nonfinite");
        vision_ms=now()-start;usdk_ms=compute_ms-api;vision_calls=calls-before;
        require(vision_calls==long(enc.size()),"vision calls");
        auto dump=env("Q35_DUMP_VIS");
        if(!dump.empty())save(dump,embedding);
    }
    // 物理 cache 依真实 token 数推进。图像独立使用 8×8 坐标，即使 main 把图像切到两块也不重置。
    bool inject(int tok,int image,bool prefill,float* dst,Position& pos){
        if(tok==image){
            require(prefill&&enabled()&&inside&&index<64&&embedding.size()==64*1024,"unexpected image pad");
            copy_n(embedding.data()+index*1024,1024,dst);
            pos={logical,logical+index/8,logical+index%8};
            if(++index==64)logical+=8;
            return true;
        }
        if(prefill){
            require(tok!=248057,"video unsupported");
            if(inside){
                require(tok==248054&&index==64,"incomplete image");
                inside=false;closed=true;
            }else if(tok==248053){
                require(enabled()&&!closed&&index==0,"expected one image");
                inside=true;
            }else require(tok!=248054,"unexpected vision_end");
        }
        pos={logical,logical,logical};++logical;
        return false;
    }
    void complete() const {
        require(!inside&&(enabled()?(index==64&&closed):index==0),"image count mismatch");
    }
};
