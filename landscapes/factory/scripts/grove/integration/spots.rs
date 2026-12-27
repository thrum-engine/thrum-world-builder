//! A tiny receiving game. It owns entity IDs and the meaning of the tag.
//! Check the terrain and ask the real Thrum reservation system to arbitrate.
use grove_worlds::{Environment, sites::Site};
use std::io;
use thrum_core::profile::Number;
use thrum_npc::{ClaimEnd, ClaimRequests, Entity, Find, Owner, SpotTag, Spots};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let env = Environment::open(&args[1], &args[2])?;
    let ground = env.ground();
    let [l, t, r, b] = ground.bounds();
    let loaded: Vec<Site> = serde_json::from_reader(io::stdin().lock())?;
    let mut spots = Spots::new();
    let interaction = SpotTag::bit(4);
    let (a, b2) = (Entity(5), Entity(8));
    let mut ready = vec![];
    let mut issues = vec![];
    let mut outside = 0;
    for (row, site) in loaded.iter().enumerate() {
        let inside = |x: f32, z: f32| x >= l && x < r && z >= t && z < b;
        if !inside(site.x, site.z) {
            outside += 1;
            continue;
        }
        if let Some(access) = &site.access {
            if !inside(access.from[0], access.from[2]) || !inside(access.target[0], access.target[2]) {
                outside += 1;
                continue;
            }
        }
        let Some((pose, spot)) = site.spot(ground, interaction) else {
            issues.push(site.id.clone());
            continue;
        };
        // A running game would keep its own persistent mapping from site.id.
        // This fixture assigns piece numbers once, for this fixed publication.
        let owner = Owner::Piece(u32::try_from(row)?);
        spots
            .place(owner, pose, &[spot])
            .map_err(|_| "Invalid spot")?;
        ready.push((owner, site, pose, spot));
    }
    let mut events = vec![];
    let mut visited = vec![];
    let mut linked = 0usize;
    let mut assets = std::collections::BTreeMap::new();
    for (owner, site, pose, spot) in ready {
        let seek = |who| Find::nearest(who, interaction, pose.place, Number::ONE);
        let found = spots
            .find(&seek(a), |_| false)
            .ok_or("No spot where expected")?;
        assert_eq!(found.spot.owner, owner);
        let id = found.spot;
        let mut requests = ClaimRequests::default();
        for who in [b2, a, b2] {
            requests.request(who, id);
        }
        spots.settle(&mut requests, &mut events);
        assert_eq!(spots.holder(id), Some(a));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].holder, b2);
        assert!(spots.find(&seek(b2).of(owner), |_| false).is_none());
        assert_eq!(spots.claim(id, b2), Err(ClaimEnd::Taken));
        assert!(spots.release(id, a));
        assert!(spots.claim(id, b2).is_ok());
        events.clear();
        spots.owner_despawned(owner, &mut events);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].holder, b2);
        assert_eq!(spots.holder(id), None);
        events.clear();
        spots
            .place(owner, pose, &[spot])
            .map_err(|_| "Reload failed")?;
        assert_eq!(spots.find(&seek(b2), |_| false).unwrap().spot, id);
        assert!(spots.holder(id).is_none());
        if let Some(asset) = &site.asset {
            *assets.entry(asset).or_insert(0_u32) += 1;
        }
        if site.parent.is_some() {
            assert!(site.distance.is_some_and(|d| d.is_finite() && d >= 0.));
            linked += 1;
        }
        visited.push(&site.id);
    }
    println!(
        "{}",
        serde_json::json!({"world":args[2],"rows":loaded.len(),"outside":outside,
        "linked":linked,"assets":assets,"verified":visited.len(),"visits":visited,"rejected":issues,
        "remainingClaims":spots.holders().count()})
    );
    Ok(())
}
