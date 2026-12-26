#pragma once
// 仅 Linux 验证用。通过回调执行实际 TFLite 的 SDK 解释器，不产生设备计时。
struct FileSource {
    std::string name;
    const std::string& getName() const{return name;}
};
using Callback=int(*)(const char*,void**,void**);
static Callback host_infer=nullptr;
struct NeuronAdapterLib {static bool SetCustomLibPath(const char*){return true;}};
namespace mtk{
enum class LLMType {INT16};
enum class LogitsKind {FULL,LAST,NONE};
struct Tokenizer{using TokenType=int;};
struct NeuronUsdkExecutor {
    std::string name;
    std::vector<std::vector<uint16_t>> in,out;
    std::map<size_t,size_t> linked;
    void linkModelIO(size_t i,size_t o){linked.emplace(i,o);}
    virtual ~NeuronUsdkExecutor()=default;
    explicit NeuronUsdkExecutor(const FileSource& f):name(f.name){}
    void setNumInputs(int n){in.resize(n);}
    void setNumOutputs(int n){out.resize(n);}
    void initialize(){
        const char* path=getenv("Q35_VISION_MANIFEST");
        std::ifstream f(name[0]=='v'?(path?path:"vision.graphs"):"graphs");
        std::string tag;int t,d,k,ni,no;float si,so,branch;
        while(f>>tag>>t>>d>>k>>si>>so>>branch>>ni>>no){
            std::vector<size_t> sz(ni+no);
            for(auto& n:sz) f>>n;
            if(tag!=name)continue;
            for(int i=0;i<ni;i++)in[i].resize(sz[i]/2);
            for(int i=0;i<no;i++)out[i].resize(sz[ni+i]/2);
            return;
        }
        abort();
    }
    size_t getModelInputSizeBytes(int j=0){return in.at(j).size()*2;}
    size_t getModelOutputSizeBytes(int j=0){return out.at(j).size()*2;}
    void* getInputBuffer(int j=0){return linked.count(j)?getOutputBuffer(linked.at(j)):in.at(j).data();}
    void* getOutputBuffer(int j=0){return out.at(j).data();}
    void registerRuntimeIO(){}
    void runInference(){
        std::vector<void*> a(in.size()), z(out.size());
        for(size_t j=0;j<in.size();j++)a[j]=getInputBuffer(j);
        for(size_t j=0;j<out.size();j++)z[j]=getOutputBuffer(j);
        if(host_infer(name.c_str(),a.data(),z.data())!=0)abort();
    }
};
}
struct LlmModelOptions{
    size_t hiddenSize=1024,numLayer=24,cacheSize=1024,promptTokenBatchSize=128,genTokenBatchSize=1;
    mtk::LLMType modelOutputType=mtk::LLMType::INT16;
};
struct LlmRuntimeOptions{
    std::string npLibPath="./libneuron_adapter.8.so";
    FileSource tokenEmbFile{"emb.bf16"};
    std::map<std::string,std::vector<FileSource>> dlaFiles;
    LlmRuntimeOptions(){
        std::ifstream f("graphs");std::string tag;int t,d,k;float si,so;
        while(f>>tag>>t>>d>>k>>si>>so){
            std::string ignored;std::getline(f,ignored);
            dlaFiles[std::to_string(t)+"t1024c"].push_back({tag});
            if(tag[0]=='h')dlaFiles["128t1024c"].push_back({tag});
        }
    }
};
