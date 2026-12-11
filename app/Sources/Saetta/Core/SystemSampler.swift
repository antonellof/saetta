// The Mac under the server, sampled as `saetta monitor` does (src/monitor.h): GPU load from the
// IOAccelerator statistics, memory from the VM statistics, swap from vm.swapusage, the thermal
// state from Foundation. Read-only, and cheap enough to run twice a second.
import Foundation
import IOKit

struct SystemSample: Equatable {
    var gpuUtil: Double? // 0...1
    var ramTotal: UInt64
    var ramUsed: UInt64
    var swapUsed: UInt64
    var thermal: ProcessInfo.ThermalState

    var thermalLabel: String {
        switch thermal {
        case .nominal: "Normal"
        case .fair: "Fair"
        case .serious: "Serious"
        case .critical: "Critical"
        @unknown default: "Unknown"
        }
    }
}

enum SystemSampler {
    static func sample() -> SystemSample {
        SystemSample(gpuUtil: gpuUtilization(), ramTotal: ProcessInfo.processInfo.physicalMemory,
                     ramUsed: ramUsed(), swapUsed: swapUsed(), thermal: ProcessInfo.processInfo.thermalState)
    }

    /// "Device Utilization %" of the first IOAccelerator that reports it.
    static func gpuUtilization() -> Double? {
        var it: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &it) == KERN_SUCCESS else { return nil }
        defer { IOObjectRelease(it) }
        var svc = IOIteratorNext(it)
        while svc != 0 {
            defer { IOObjectRelease(svc); svc = IOIteratorNext(it) }
            guard let prop = IORegistryEntryCreateCFProperty(svc, "PerformanceStatistics" as CFString, kCFAllocatorDefault, 0)?
                .takeRetainedValue() as? [String: Any] else { continue }
            if let u = prop["Device Utilization %"] as? NSNumber { return min(1, max(0, u.doubleValue / 100)) }
        }
        return nil
    }

    /// Active, wired and compressed pages, as Activity Monitor's "Memory Used" counts app memory.
    static func ramUsed() -> UInt64 {
        var stats = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.stride / MemoryLayout<integer_t>.stride)
        let kr = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count) }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        let page = UInt64(vm_kernel_page_size)
        let pages = UInt64(stats.active_count) + UInt64(stats.wire_count) + UInt64(stats.compressor_page_count)
        return pages * page
    }

    static func swapUsed() -> UInt64 {
        var sw = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &sw, &size, nil, 0) == 0 else { return 0 }
        return sw.xsu_used
    }
}
