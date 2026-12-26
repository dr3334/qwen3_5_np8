"""W4A16 重校准，独立合成语料，冻结评价题。各层输入以 FP16 存盘，统计时使用 FP32。"""
from load_fp import *
samples=[
("用简单的话介绍春天的天气，写两句话。","春天气温逐渐回升，早晚偶尔还有凉意。轻柔的雨落在田野里，新叶和花朵一天天舒展开来。"),
("A small shop has 48 pens. It sells 19 on Monday and 7 on Tuesday. How many remain?","Subtract both days of sales from the original stock. The shop has 48 - 19 - 7 = 22 pens left."),
("Give a clear explanation of the water cycle.","Warmth from the sun evaporates water from lakes and oceans. The vapor rises, cools, and condenses into clouds. Rain or snow returns the water to the surface. Streams carry it back toward the sea, and some soaks deep into the ground."),
("请指出下面句子中的动词。小树苗在院子里慢慢长大了。","句中的动词是“长大”，表示树苗发生了变化。"),
("用英文介绍一间小型图书馆的开放时间。","The library opens at nine in the morning and closes at six in the evening. Visitors may borrow up to five books. A reading room on the second floor stays open until eight on Wednesdays."),
("Write a Python routine to add up an iterable of prices.","def total(prices):\n    value = 0\n    for price in prices:\n        value += price\n    return value\n\nThis walks through the prices once. For currency, supply decimal values so that rounding follows the rules for that currency."),
("Summarize a bug report for a developer. A user clicks Export before opening a file and the app closes.","Export is available before a document has been loaded. Clicking it with an empty document closes the process. Disable export until a document is ready, and handle the missing document in the command handler as well."),
("按时间顺序介绍从播种到收获的主要步骤。","先整理土壤，再播种和浇水。种子发芽后，保持适量的光照和水分，及时清除杂草。等果实成熟，再选择合适的天气采收，按大小分类保存。"),
("List three materials used in a garden shed and explain the purpose of each.","1. Timber forms a light frame.\n2. Metal panels keep rain away from the tools.\n3. Gravel below the floor helps water drain away after a storm."),
("What is a binary search? Give an example.","Binary search finds a value in a sorted sequence by checking the middle item and discarding the half that cannot contain the target. To find 8 in [2, 4, 6, 8, 10], compare it with 6. Search the last two items and stop at 8."),
("整理会议记录。会议决定下周做适配测试，研发负责准备固件，测试组负责汇总延迟。","下周开展适配测试。研发组准备可安装的固件，并标明版本。测试组记录每个用例的延迟和设备状态，提交对比表。"),
("Return a compact JSON object with the counts for red, black and white balls, respectively 4, 12 and 6.",'{"red":4,"black":12,"white":6}'),
("Explain the difference between a map and a set in C++.","A set stores unique keys. A map stores keys together with associated values. For example, a set can record which words occur in a book. A map can count how often each word occurs. The standard ordered containers support lookup, insertion and removal in logarithmic time."),
("把“窗外下着小雪，街上很安静”翻译成日语。","窓の外では小雪が降っていて、通りはとても静かです。"),
("Describe how to check a bicycle before riding.","Squeeze both brake levers and check that the wheels stop. Inspect each tire for cuts, then check its pressure. Turn the handlebars, look for loose parts, and make sure the saddle is secure. Take a short slow ride before entering traffic."),
("编写一段小学生能理解的文字，解释为什么月亮看起来会变形。","月亮本身没有变形。太阳总是照亮月球的一半。当月球绕着地球转时，我们看到的亮面大小会改变。有时像弯弯的小船，有时像圆圆的盘子。"),
("Give a SQL example for counting orders by customer and explain the output.","SELECT customer_id, COUNT(*) AS orders\nFROM orders\nGROUP BY customer_id\nORDER BY orders DESC;\n\nEach row shows one customer and the number of matching orders. Customers with no orders are absent because this query reads only the orders table."),
("Extract the date and room number from this message. Training starts on 2025-04-02 in Room 805.","Date 2025-04-02. Room 805."),
("把这段观察整理为一段话。气温二十度，风向偏北，下午有零星小雨，车站附近有积水。","今天气温约为二十摄氏度，吹偏北风。下午出现了零星小雨，车站附近的低洼处有积水。"),
("A user needs to cut a 2.4 m shelf into pieces 30 cm wide. Ignore blade width. Show the calculation.","Convert the shelf length to centimeters. It is 240 cm long. Dividing by 30 gives 8 equal pieces."),
("Write the start of an adventure set in an old railway station.","The clock above platform six had stopped at midnight. Every other clock showed half past four. Mara shook the rain from her coat, counted the empty benches and heard someone behind the ticket window whisper her name. A folded timetable slipped through the narrow opening. The only train on it left in two minutes."),
("请按输入顺序保留不重复的数字，说明思路。输入为 1, 8, 8, 6, 1, 2, 2, 5。","输出为 1, 8, 6, 2, 5。用一个集合记录已经出现的数字，依次扫描输入。遇到新数字就加入集合并写入输出，遇到重复数字就跳过。"),
("Translate this into Spanish. The post office moved across the street last year.","La oficina de correos se trasladó al otro lado de la calle el año pasado."),
("编写两个关于森林的四字词语。","郁郁葱葱、枝繁叶茂。"),
("Outline the measurements for comparing two implementations of matrix multiplication.","Choose realistic matrix sizes and identical input values. Check the products against a higher precision computation first. Time warm runs and report setup separately. Repeat in both orders, record individual timings, and include the matrix dimensions, data type, processor and thread count in the final table."),
("Describe a winter market in a busy town. Use natural sentences and specific details.","Before sunrise the bakers unload crates of bread next to the square. A man in a red hat pours warm tea into cups and counts the change on his counter. Near the gate a child tries on mittens while her father asks the vendor for a smaller pair. Lights from the stalls reflect in the wet paving stones. By noon the air smells of oranges, wood smoke and hot pastry."),
("把以下数据转换为表格。东区 54 台，西区 67 台，南区 23 台。","| 地区 | 数量 |\n|---|---:|\n| 东区 | 54 |\n| 西区 | 67 |\n| 南区 | 23 |\n| 合计 | 144 |"),
("Why does a metal spoon feel colder than a wooden one in the same room?","Both objects can be at the same temperature. Metal conducts heat away from the skin faster than wood. The skin cools more quickly, which creates a stronger sensation of cold."),
("Summarize these system logs. 08:04 started, 08:05 input ready, 08:06 completed 12 batches, 08:08 drained queue.","The worker started at 08:04 and received input a minute later. By 08:06 it had completed twelve batches. It finished draining the queue at 08:08, four minutes after startup."),
("用一段话解释向量化的好处。","向量化可以让处理器一次对多个数据执行相同操作，减少循环控制的开销。连续存储的数据更容易批量读写。实际收益还取决于数据量、缓存命中率以及访存带宽。"),
("What are two ways to reduce waste when packing a lunch?","Use a reusable container and a washable water bottle. Pack only the portions you plan to eat, and save any extra food for another meal."),
("请用中文为软件的离线帮助功能写一段说明，提到搜索、上一页和书签。","在没有网络的情况下也可以打开帮助文档。输入关键词搜索相关章节，单击标题阅读详细内容。使用上一页按钮返回刚才的位置，常用页面可以加入书签。")
]
dest=Path('cal_ext')
dest.mkdir(exist_ok=True)
names={}
handles=[]
def add(mod,name):
    def hook(module,args):
        x=args[0].detach().reshape(-1,args[0].shape[-1])
        if name not in names:names[name]=x.shape[1]
        with (dest/(name+'.f16')).open('ab') as f:x.half().numpy().tofile(f)
    handles.append(mod.register_forward_pre_hook(hook))
for j,layer in enumerate(model.model.layers):
    a=getattr(layer,'linear_attn',None)
    add(a.in_proj_qkv if a else layer.self_attn.q_proj,f'l{j}q')
    add(a.out_proj if a else layer.self_attn.o_proj,f'l{j}o')
    add(layer.mlp.gate_proj,f'l{j}g')
    add(layer.mlp.down_proj,f'l{j}d')
assert not list(dest.glob('*.f16')),'use an empty calibration directory'
lengths=[]
for q,a in samples:
    ids=text(q)+p.tokenizer(a+'<|im_end|>\n',add_special_tokens=False).input_ids
    states=model.model(input_ids=torch.tensor([ids]),use_cache=False).last_hidden_state
    with (dest/'head.f16').open('ab') as out:states[0].half().numpy().tofile(out)
    lengths.append(len(ids))
    print(len(lengths),len(ids),flush=True)
names['head']=1024
for k,d in names.items():assert (dest/(k+'.f16')).stat().st_size==2*d*sum(lengths)
print('calibration',sum(lengths),len(names))
(dest/'stats.json').write_text(json.dumps(dict(samples=len(samples),lengths=lengths,tokens=sum(lengths),width=names),indent=2))
