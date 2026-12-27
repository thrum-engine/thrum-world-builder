//! Read only the active publication through Thrum's own manifest API.
//! Hash verification is separate from loading and includes the manifest.
use std::collections::BTreeMap;
use std::error::Error;
use thrum_asset::AssetStore;

fn main() -> Result<(), Box<dyn Error>> {
    let store = AssetStore::new(std::env::args_os().nth(1).ok_or("Pass a store")?);
    let head = store.read_head()?.ok_or("Missing HEAD")?;
    let manifest = store.load_manifest(&head)?;
    head.manifest.verify(&store.map(&head.manifest)?)?;
    let mut products = BTreeMap::new();
    for entry in manifest.entries() {
        let hash = entry.product;
        let key = hash.to_hex();
        if let Some(len) = products.get(&key) {
            if *len != entry.byte_len {
                return Err("The same product has two lengths".into());
            }
            continue;
        }
        let bytes = store.map(&hash)?;
        if bytes.len() as u64 != entry.byte_len {
            return Err(format!("Wrong product size for {}", entry.name).into());
        }
        hash.verify(&bytes)?;
        products.insert(key, entry.byte_len);
    }
    println!("{} {} {}", head.manifest.to_hex(), head.generation, manifest.entries().count());
    for (product, len) in products {
        println!("{product} {len}");
    }
    Ok(())
}
