//! P0-1 pass profiler: the submits of a running capture, and the text report of a capture.
//!
//! A multi-submit capture must not change what it measures. Each of its submits writes its timestamps into a slot of its own and
//! is not waited for; the report is made once the last one has been handed over (`CommandBatch` commit, Phase 3).
//! `scripts/nm-perf/parse_nm_prof.py` of the sheng workspace reads the report.

use crate::NmPm4PassProfileEntry;
use native_metal_schema::NmResourceToken;
use std::fmt::Write as _;

/// 64-bit GPU timestamps one submit may write.
pub(crate) const SLOT_TIMESTAMPS: usize = 2048;
pub(crate) const SLOT_BYTES: u64 = SLOT_TIMESTAMPS as u64 * 8;
/// The always-on counter behind the timestamps runs at 19.2 MHz.
const TICKS_PER_US: f64 = 19.2;

/// One profiled submit, kept until its timestamps can be read.
pub(crate) struct ProfSubmit {
    pub slot: u32,
    pub submit_id: u64,
    pub fence: u64,
    /// Drawables the submit hands over for display.
    pub presents: u64,
    /// When the submit was handed to the kernel driver, in ns since the device was created.
    pub cpu_submit_ns: u64,
    pub entries: Vec<NmPm4PassProfileEntry>,
    pub total_slots: u32,
    pub batch_start: u32,
    pub batch_end: u32,
}

/// A running multi-submit capture and the timestamp BO it owns.
pub(crate) struct ProfCapture {
    pub as_gen: u64,
    pub token: NmResourceToken,
    pub gpu_va: u64,
    pub cpu_ptr: usize,
    pub records: Vec<ProfSubmit>,
    pub elided_empty: u32,
    target: u32,
    free: Vec<u32>,
}

impl ProfCapture {
    pub fn new(as_gen: u64, token: NmResourceToken, gpu_va: u64, cpu_ptr: usize, target: u32) -> Self {
        Self {
            as_gen,
            token,
            gpu_va,
            cpu_ptr,
            records: Vec::with_capacity(target as usize),
            elided_empty: 0,
            target,
            free: (0..target).rev().collect(),
        }
    }

    /// A slot for the submit being prepared; `None` when all are taken by submits under way.
    pub fn take_slot(&mut self) -> Option<u32> {
        self.free.pop()
    }

    /// Returns the slot of a submit that failed or had nothing to profile.
    pub fn give_back(&mut self, slot: u32) {
        self.free.push(slot);
    }

    pub fn slot_va(&self, slot: u32) -> u64 {
        self.gpu_va + u64::from(slot) * SLOT_BYTES
    }

    pub fn bo_bytes(target: u32) -> u64 {
        u64::from(target) * SLOT_BYTES
    }

    pub fn is_complete(&self) -> bool {
        self.records.len() >= self.target as usize
    }

    /// The report of all recorded submits, from the timestamps of the whole BO.
    pub fn report(&self, pid: u32, timestamps: &[u64]) -> String {
        let mut totals = Totals::default();
        let mut body = String::new();
        let mut prev_end = 0u64;
        for record in &self.records {
            let first = record.slot as usize * SLOT_TIMESTAMPS;
            let ts = timestamps.get(first..first + SLOT_TIMESTAMPS).unwrap_or(&[]);
            body.push_str(&submit_report(pid, record, ts, Some(&mut prev_end), true, &mut totals));
        }
        let presents: u64 = self.records.iter().map(|r| r.presents).sum();
        let t = &totals;
        let passes = t.gmem.0 + t.sys.0 + t.cs.0 + t.cs_ind.0 + t.blit.0;
        format!(
            "[NM-PROF-MULTI pid={} submits={}/{} elided_empty={}] deferred=1 total={:.2}ms gap={:.2}ms (gmem={:.2}ms/{} sys={:.2}ms/{} cs={:.2}ms/{} csind={:.2}ms/{} blit={:.2}ms/{} other={:.2}ms) draws={} bar={} presents={}\n{}",
            pid,
            self.records.len(),
            self.target,
            self.elided_empty,
            t.total_us / 1000.0,
            t.gap_us / 1000.0,
            t.gmem.0 / 1000.0,
            t.gmem.1,
            t.sys.0 / 1000.0,
            t.sys.1,
            t.cs.0 / 1000.0,
            t.cs.1,
            t.cs_ind.0 / 1000.0,
            t.cs_ind.1,
            t.blit.0 / 1000.0,
            t.blit.1,
            (t.total_us - passes) / 1000.0,
            t.draws,
            t.bar,
            presents,
            body
        )
    }
}

/// Sums over the submits of a report; per pass kind `(us, passes)`.
#[derive(Default)]
pub(crate) struct Totals {
    total_us: f64,
    gap_us: f64,
    gmem: (f64, u32),
    sys: (f64, u32),
    cs: (f64, u32),
    cs_ind: (f64, u32),
    blit: (f64, u32),
    draws: u32,
    bar: u32,
}

/// The `[NM-PROF ...]` line of one submit and a line per pass. `prev_end` is the end of the submit before it in the same capture,
/// for the gap between the two. Without `all_passes` a submit of more than 30 passes lists only those of 100 us and more.
pub(crate) fn submit_report(
    pid: u32,
    record: &ProfSubmit,
    ts: &[u64],
    prev_end: Option<&mut u64>,
    all_passes: bool,
    totals: &mut Totals,
) -> String {
    let tick = |slot: u32| ts.get(slot as usize).copied().unwrap_or(0);
    let to_us = |start: u32, end: u32| tick(end).saturating_sub(tick(start)) as f64 / TICKS_PER_US;
    let total_us = to_us(record.batch_start, record.batch_end);
    let (start_ts, end_ts) = (tick(record.batch_start), tick(record.batch_end));
    let mut gap_us = 0.0;
    if let Some(prev_end) = prev_end {
        if *prev_end > 0 && start_ts >= *prev_end {
            gap_us = (start_ts - *prev_end) as f64 / TICKS_PER_US;
        }
        if end_ts > 0 {
            *prev_end = end_ts;
        }
    }
    let entries = &record.entries;
    let (mut gmem, mut sys, mut cs, mut cs_ind, mut blit) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut draws, mut bar) = (0u32, 0u32);
    for e in entries {
        let us = to_us(e.ts_start_slot, e.ts_end_slot);
        bar += e.barriers_before;
        let (sum, total) = match e.kind {
            1 => (&mut gmem, &mut totals.gmem),
            2 => (&mut sys, &mut totals.sys),
            3 => (&mut cs, &mut totals.cs),
            4 => (&mut blit, &mut totals.blit),
            5 => (&mut cs_ind, &mut totals.cs_ind),
            _ => continue,
        };
        *sum += us;
        total.0 += us;
        total.1 += 1;
        if e.kind <= 2 {
            draws += u32::from(e.draws);
        }
    }
    totals.total_us += total_us;
    totals.gap_us += gap_us;
    totals.draws += draws;
    totals.bar += bar;
    let mut report = String::with_capacity(4096);
    let _ = writeln!(
        report,
        "[NM-PROF pid={} sub=#{} fence={}] total={:.2}ms gap={:.1}us (gmem={:.2}ms sys={:.2}ms cs={:.2}ms csind={:.2}ms blit={:.2}ms other={:.2}ms) entries={} slots={} draws={} bar={} present={} cpu_submit_us={:.1} gpu_ts={}..{}",
        pid,
        record.submit_id,
        record.fence,
        total_us / 1000.0,
        gap_us,
        gmem / 1000.0,
        sys / 1000.0,
        cs / 1000.0,
        cs_ind / 1000.0,
        blit / 1000.0,
        (total_us - (gmem + sys + cs + cs_ind + blit)) / 1000.0,
        entries.len(),
        record.total_slots,
        draws,
        bar,
        record.presents,
        record.cpu_submit_ns as f64 / 1000.0,
        start_ts,
        end_ts
    );
    for (idx, e) in entries.iter().enumerate() {
        let us = to_us(e.ts_start_slot, e.ts_end_slot);
        if us >= 100.0 || entries.len() <= 30 || all_passes {
            pass_line(&mut report, idx, e, us);
        }
    }
    report
}

fn pass_line(report: &mut String, idx: usize, e: &NmPm4PassProfileEntry, us: f64) {
    let kind_s = match e.kind {
        1 => match e.flags & 3 {
            3 => "GMEM+VSC+LRZ",
            1 => "GMEM+VSC",
            2 => "GMEM+LRZ",
            _ => "GMEM",
        },
        2 => {
            if (e.flags & 2) != 0 {
                "SYS+LRZ"
            } else {
                "SYSMEM"
            }
        }
        3 => "COMPUTE",
        4 => match e.c0_fmt {
            20 => "BLIT_FILL",
            21 => "BLIT_CBUF",
            22 => "BLIT_B2T",
            23 => "BLIT_T2B",
            24 => "BLIT_CTEX",
            25 => "BLIT_CLRT",
            26 => "BLIT_MIPS",
            _ => "BLIT",
        },
        5 => "CS_IND",
        _ => "OTHER",
    };
    if e.kind == 4 {
        let extra = if e.c0_fmt == 21 {
            format!("bytes={} {}", e.width, if (e.flags & 1) != 0 { "UNALIGN64" } else { "mod64ok" })
        } else if e.c0_fmt == 20 {
            format!("bytes={}", e.width)
        } else {
            format!("{}x{} fmt=f{} d/m={}", e.width, e.height, e.ds_fmt, e.draws)
        };
        let _ = writeln!(report, "  #{:02} {:10} {:36} bar={} -> {:7.1} us", idx, kind_s, extra, e.barriers_before, us);
        return;
    }
    if e.kind == 5 {
        let _ = writeln!(
            report,
            "  #{:02} {:10} local={}x{}x{} {:22} bar={} -> {:7.1} us",
            idx,
            kind_s,
            e.width,
            e.height,
            e.draws,
            if (e.flags & 1) != 0 { "SCRATCH_M2M" } else { "direct16B" },
            e.barriers_before,
            us
        );
        return;
    }
    let flag = |bit: u16, yes: &'static str, no: &'static str| if (e.flags & bit) != 0 { yes } else { no };
    let c0_lay = flag(8, "UBWC", flag(16, "T63", "LIN"));
    let ds_s = if (e.flags & 4) != 0 {
        format!("ds=f{}/{}{}{}", e.ds_fmt, flag(32, "U", "T"), flag(64, "L", ""), flag(128, "S", ""))
    } else {
        "ds=none".to_string()
    };
    let fs_s = if e.kind == 1 || e.kind == 2 {
        let fs = |bit: u32, yes: &'static str, no: &'static str| if (e.fs_stats & (1 << bit)) != 0 { yes } else { no };
        format!(
            " fs={}/{}i{}{}{}{}{}{}",
            e.fs_stats & 0x3F,
            (e.fs_stats >> 6) & 0x3F,
            (e.fs_stats >> 17) & 0xFF,
            fs(13, " W64", " W128"),
            fs(12, " SP", ""),
            fs(14, " LZ", ""),
            fs(15, " KL", ""),
            fs(16, " PF", ""),
        )
    } else {
        String::new()
    };
    let _ = writeln!(
        report,
        "  #{:02} {:8} {:4}x{:<4} mrt={} tiles={:<2} draws={:<4} c0=f{}/{}{}{} {} bar={} fl={}{}{}{} -> {:7.1} us",
        idx,
        kind_s,
        e.width,
        e.height,
        e.mrt,
        e.tiles,
        e.draws,
        e.c0_fmt,
        c0_lay,
        flag(256, "L", ""),
        flag(512, "S", ""),
        ds_s,
        e.barriers_before,
        flag(1024, "F", "."),
        flag(2048, "B", "."),
        flag(4096, "R", "."),
        fs_s,
        us
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(slot: u32, presents: u64, cpu_submit_ns: u64) -> ProfSubmit {
        let sys = NmPm4PassProfileEntry {
            kind: 2, width: 512, height: 384, draws: 10, mrt: 4, flags: 2 | 4 | 8 | 64 | 128 | 256 | 512,
            c0_fmt: 92, ds_fmt: 260, ts_start_slot: 1, ts_end_slot: 2, barriers_before: 3,
            fs_stats: 9 | (1 << 13) | (1 << 14) | (80 << 17), ..Default::default()
        };
        let blit = NmPm4PassProfileEntry {
            kind: 4, width: 416, c0_fmt: 21, flags: 1, ts_start_slot: 2, ts_end_slot: 3, ..Default::default()
        };
        ProfSubmit {
            slot, submit_id: 10 + u64::from(slot), fence: 500 + u64::from(slot), presents, cpu_submit_ns,
            entries: vec![sys, blit], total_slots: 4, batch_start: 0, batch_end: 3,
        }
    }

    fn capture(records: Vec<ProfSubmit>) -> ProfCapture {
        let token = NmResourceToken { id: 7, generation: 1, kind: 0, flags: 0 };
        let mut c = ProfCapture::new(3, token, 0x1000, 0, records.len() as u32);
        c.records = records;
        c
    }

    #[test]
    fn prof_capture_report_places_every_submit_on_both_clocks() {
        // Two submits with 600 us of work each, 100 us apart on the GPU; written into slots 1 and 0.
        let mut ts = vec![0u64; 2 * SLOT_TIMESTAMPS];
        ts[SLOT_TIMESTAMPS..][..4].copy_from_slice(&[19_200, 19_200, 28_800, 30_720]);
        ts[..4].copy_from_slice(&[32_640, 32_640, 42_240, 44_160]);
        let c = capture(vec![record(1, 0, 1_500_000), record(0, 1, 2_250_500)]);
        let report = c.report(42, &ts);
        let lines: Vec<&str> = report.lines().collect();
        assert_eq!(lines.len(), 7);
        assert_eq!(
            lines[0],
            "[NM-PROF-MULTI pid=42 submits=2/2 elided_empty=0] deferred=1 total=1.20ms gap=0.10ms (gmem=0.00ms/0 sys=1.00ms/2 cs=0.00ms/0 csind=0.00ms/0 blit=0.20ms/2 other=0.00ms) draws=20 bar=6 presents=1"
        );
        assert_eq!(
            lines[1],
            "[NM-PROF pid=42 sub=#11 fence=501] total=0.60ms gap=0.0us (gmem=0.00ms sys=0.50ms cs=0.00ms csind=0.00ms blit=0.10ms other=0.00ms) entries=2 slots=4 draws=10 bar=3 present=0 cpu_submit_us=1500.0 gpu_ts=19200..30720"
        );
        assert_eq!(lines[2], "  #00 SYS+LRZ   512x384  mrt=4 tiles=0  draws=10   c0=f92/UBWCLS ds=f260/TLS bar=3 fl=... fs=9/0i80 W64 LZ ->   500.0 us");
        assert_eq!(lines[3], "  #01 BLIT_CBUF  bytes=416 UNALIGN64                  bar=0 ->   100.0 us");
        assert!(lines[4].contains("fence=500] total=0.60ms gap=100.0us"));
        assert!(lines[4].ends_with("present=1 cpu_submit_us=2250.5 gpu_ts=32640..44160"));
    }

    #[test]
    fn prof_capture_survives_missing_timestamps() {
        let report = capture(vec![record(0, 0, 0)]).report(42, &[]);
        assert!(report.contains("total=0.00ms gap=0.0us"));
    }

    #[test]
    fn prof_capture_slots_are_reused_after_a_failed_submit() {
        let token = NmResourceToken { id: 7, generation: 1, kind: 0, flags: 0 };
        let mut c = ProfCapture::new(3, token, 0x1000, 0, 2);
        assert_eq!((c.take_slot(), c.take_slot(), c.take_slot()), (Some(0), Some(1), None));
        assert_eq!(c.slot_va(1), 0x1000 + SLOT_BYTES);
        c.give_back(1);
        c.records.push(record(0, 0, 0));
        assert!(!c.is_complete());
        assert_eq!(c.take_slot(), Some(1));
        c.records.push(record(1, 0, 0));
        assert!(c.is_complete());
        assert_eq!(ProfCapture::bo_bytes(256), 4 * 1024 * 1024);
    }
}
