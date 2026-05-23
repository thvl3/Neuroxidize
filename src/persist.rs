use std::fs;
use std::io;
use std::path::Path;

use crate::world::World;

pub fn save<P: AsRef<Path>>(world: &World, path: P) -> io::Result<()> {
    let bytes = bincode::serialize(world)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::write(path, bytes)
}

pub fn load<P: AsRef<Path>>(path: P) -> io::Result<World> {
    let bytes = fs::read(path)?;
    let mut world: World = bincode::deserialize(&bytes)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    // Restore spatial grids that were skipped during serialization.
    world.food_grid = crate::world::SpatialGrid::new(
        world.width,
        world.height,
        world.config.spatial_grid_cell_size,
    );
    world.creature_grid = crate::world::SpatialGrid::new(
        world.width,
        world.height,
        world.config.spatial_grid_cell_size,
    );
    world.rebuild_grids();
    Ok(world)
}
