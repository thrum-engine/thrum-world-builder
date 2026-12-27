// A headless survey of reachable ground through the player's mover. Store
// the sampled component separately from the heightfield or any input route.
impl Motor {
    fn reset_probe(&mut self, [x, z]: [f32; 2]) {
        self.x = x;
        self.z = z;
        self.y = self.ground.at(x, z);
        self.head = self.y;
        self.metres = 0.;
        self.wading = 0.;
        self.deepest = 0.;
        self.blocked = 0;
        self.ticks = 0;
    }

    // Follow this edge using walking inputs, including a partial last tick.
    // Reject a slide even if the remaining path could make up the distance.
    fn walk_line(&mut self, [a, b]: [f32; 2]) -> bool {
        let span = (a - self.x).hypot(b - self.z);
        let max = self.ground.player.walk_mps / 60.;
        let n = (span / max).ceil().max(1.) as usize;
        if n > 4096 {
            return false;
        }
        for left in (1..=n).rev() {
            let (dx, dz) = ((a - self.x) / left as f32, (b - self.z) / left as f32);
            let (u, v) = (self.x + dx, self.z + dz);
            self.translate(dx, dz);
            self.ticks += 1;
            if self.blocked != 0 || (self.x - u).hypot(self.z - v) > 1e-5 {
                return false;
            }
        }
        (self.x - a).hypot(self.z - b) <= 1e-5
    }

    pub fn reach(&mut self, out: &std::path::Path) -> Result<Value> {
        use std::{collections::VecDeque, fs};
        let [l, t, r, b] = self.ground.bounds;
        let home = [self.start[0], self.start[1]];
        self.reset_probe(home);
        if !self.ground.admits(self.x, self.z, self.y) {
            return Err("Opening is blocked".into());
        }
        let w = ((r - l) / self.ground.step).ceil() as usize;
        let h = ((b - t) / self.ground.step).ceil() as usize;
        let count = w
            .checked_mul(h)
            .filter(|n| *n > 0 && *n <= 2_000_000)
            .ok_or("Survey a smaller section")?;
        let (sx, sz) = ((r - l) / w as f32, (b - t) / h as f32);
        let point = |i: usize| {
            [
                l + (i % w) as f32 * sx + sx * 0.5,
                t + (i / w) as f32 * sz + sz * 0.5,
            ]
        };
        let mut state = vec![0u8; count];
        let mut prev = vec![count; count];
        let mut queue = VecDeque::new();
        let mut attempts = 0u64;
        let mut steps = 0u64;
        let mut stand = 0usize;
        let mut joined = 0usize;
        let mut last = count;
        for (i, s) in state.iter_mut().enumerate() {
            let [x, z] = point(i);
            if !self.ground.admits(x, z, self.ground.at(x, z)) {
                continue;
            }
            stand += 1;
            *s = 1;
            if (home[0] - x).abs() > sx || (home[1] - z).abs() > sz {
                continue;
            }
            self.reset_probe(home);
            attempts += 1;
            if self.walk_line(point(i)) {
                *s = 2;
                queue.push_back(i);
            }
            steps += self.ticks;
        }
        while let Some(i) = queue.pop_front() {
            joined += 1;
            last = i;
            let col = i % w;
            for k in [
                (col > 0).then(|| i - 1),
                (col + 1 < w).then_some(i + 1),
                (i >= w).then(|| i - w),
                (i + w < count).then_some(i + w),
            ]
            .into_iter()
            .flatten()
            {
                if state[k] != 1 {
                    continue;
                }
                self.reset_probe(point(i));
                attempts += 1;
                if self.walk_line(point(k)) {
                    state[k] = 2;
                    prev[k] = i;
                    queue.push_back(k);
                }
                steps += self.ticks;
            }
        }
        if joined == 0 {
            return Err("No directly reachable sample near opening".into());
        }
        let mut path = vec![];
        while last != count {
            state[last] = 3;
            path.push(point(last));
            last = prev[last];
        }
        path.push(home);
        path.reverse();
        self.reset_probe(home);
        for &goal in &path[1..] {
            if !self.walk_line(goal) {
                return Err("Could not replay survey".into());
            }
        }
        fs::write(out.join("reach.u8"), &state)?;
        fs::write(out.join("walked.json"), serde_json::to_string(&path)?)?;
        let area = sx * sz;
        Ok(json!({
            "bounds":self.ground.bounds,"size":[w,h],"cell":[sx,sz],
            "origin":home,"maxGrade":self.ground.player.max_grade.unwrap_or(1.0),
            "playerRadius":self.ground.player.radius,"walkMps":self.ground.player.walk_mps,
            "mask":"reach.u8","key":["excluded","disconnected","connected","replayed"],
            "estimator":"Cell centres. Four neighbours. Direct movement at walking speed, 60 Hz.",
            "samples":count,"standable":stand,"reachable":joined,
            "standableM2":area*(stand as f32),"reachableM2":area*(joined as f32),
            "detachedM2":area*((stand-joined) as f32),"examinedEdges":attempts,
            "movementTicks":steps,"witness":"walked.json","replay":{"cells":path.len()-1,
            "ticks":self.ticks,"travelM":self.metres,"wadedM":self.wading,"maxDepthM":self.deepest,"blocked":self.blocked,"foot":[self.x,self.y,self.z]}
        }))
    }
}
