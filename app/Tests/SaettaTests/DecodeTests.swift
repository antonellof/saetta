// The app's decoders against the JSON the saetta binary prints (shapes from src/control.c,
// src/wizard.c, src/download.c and src/stats.c). SAETTA_BIN, when set, is also run live.
import Foundation
import Testing
@testable import Saetta

@Suite struct DecodeTests {
    @Test func status() throws {
        let s = try JSONDecoder().decode(StatusJSON.self, from: Data(#"{"server":{"pid":12,"port":8080,"autostop":false},"kept":false,"sessions":[{"pid":19,"agent":"claude"}],"inproc":null}"#.utf8))
        #expect(s.server?.port == 8080)
        #expect(s.sessions.first?.agent == "claude")
        let n = try JSONDecoder().decode(StatusJSON.self, from: Data(#"{"server":null,"kept":false,"sessions":[],"inproc":{"pid":3,"state":"serving","ctx":65536,"model":"qwen4-35b-a3b","dir":"/m"}}"#.utf8))
        #expect(n.server == nil && n.inproc?.state == "serving")
    }

    @Test func modelList() throws {
        let j = #"{"chip":"Apple M5 Max","ram_bytes":137438953472,"models_dir":"/Users/u/Models","free_disk_bytes":5,"recommended":"qwen4-35b","last_pack":null,"last_agent":"code","models":[{"name":"qwen4-35b","title":"Qwen4","dir":"/Users/u/Models/a/b","download":"qwen4-35b","ram_gb":48,"disk_gb":33,"downloaded":true,"fits":true,"room":true,"recommended":true,"last":false},{"name":"x","title":"found","dir":"/d","download":null,"ram_gb":40,"disk_gb":0,"downloaded":true,"fits":true,"room":true,"recommended":false,"last":false}]}"#
        let l = try JSONDecoder().decode(ModelList.self, from: Data(j.utf8))
        #expect(l.models.count == 2)
        #expect(l.models[0].packArg == "qwen4-35b")
        #expect(l.models[1].packArg == "/d") // a folder found on disk is served by its path
    }

    @Test func metrics() throws {
        let j = #"{"pid":98701,"port":8080,"model":"qwen4-35b-a3b","pack":"Qwen4-35B-A3B-4bit-text","ctx":1048576,"started":1,"now":29,"gpu_allocated":40209891328,"gpu_working_set":115448725504,"state":"idle","api":"anthropic","prompt_total":27013,"prompt_done":27013,"reused":26968,"gen":273,"passes":143,"max_tokens":32000,"elapsed_s":1.99,"tok_s":0.0,"requests":6,"prompt_tokens":145821,"reused_tokens":138079,"output_tokens":3580,"output_passes":1948,"ck":[27012,27285],"convs":1,"recent":[{"end":1796918609,"api":"anthropic","prompt":23154,"reused":15966,"output":125,"passes":64,"prefill_ms":1986,"decode_ms":750,"finish":"tool_calls"}],"conversations":[{"tokens":27285,"cap":65536,"last":1796918631,"active":true}]}"#
        let m = try JSONDecoder().decode(Metrics.self, from: Data(j.utf8))
        #expect(m.recent.count == 1)
        #expect(abs(m.recent[0].decodeRate - 166.67) < 0.1)
        #expect(abs(m.recent[0].prefillRate - 3619.3) < 1)
    }

    @Test func downloadEvents() throws {
        let e = try JSONDecoder().decode(DownloadEvent.self, from: Data(#"{"event":"progress","pack":"coder","done":10,"need":20,"rate":5,"files_done":1,"files":3,"eta_s":2}"#.utf8))
        #expect(e.need == 20)
        let x = try JSONDecoder().decode(DownloadEvent.self, from: Data(#"{"event":"error","pack":"","error":"UnknownPack"}"#.utf8))
        #expect(x.error == "UnknownPack")
    }

    @Test func versions() {
        #expect(Updater.newer("0.42.0", than: "0.41.10"))
        #expect(!Updater.newer("0.41.10", than: "0.41.10"))
        #expect(Updater.newer("1.0", than: "0.99.9"))
    }

    @Test func lines() {
        var s = LineSplitter()
        #expect(s.feed(Data("{\"a\":1}\n{\"b\"".utf8)).count == 1)
        #expect(s.feed(Data(":2}\n\n".utf8)).map { String(decoding: $0, as: UTF8.self) } == ["{\"b\":2}"])
    }

    /// The real binary's output decodes (run with SAETTA_BIN=build/bin/saetta).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["SAETTA_BIN"] != nil)) func liveBinary() async throws {
        _ = try await CLI.json(StatusJSON.self, ["status", "--json"])
        let l = try await CLI.json(ModelList.self, ["download", "--list"])
        #expect(!l.models.isEmpty)
        _ = try await CLI.json(StateJSON.self, ["state", "--json"])
    }
}
